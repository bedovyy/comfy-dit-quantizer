"""Fused block-level Triton kernels for GPTQ, LDLQ, and GPTAQ column loops.

Replaces up to 128 sequential PyTorch kernel launches per block with a single
Triton launch across all 10 built-in quantization formats (`int8_tensorwise`,
`convrot_w4a4`, `nvfp4`, `mxfp8`, `float8_e4m3fn`, `float8_e5m2`,
`w3a8_int8`..`w6a8_int8`), including `actorder` permutations.
"""
from __future__ import annotations

import torch

from . import (
    HAS_TRITON,
    is_triton_compile_error,
    mark_triton_kernel_failed,
    tl,
    triton,
    triton_available,
    triton_fp8_supported,
    triton_kernel_failed,
)


def perm_to_int32(
    index: torch.Tensor | list[int] | None, device: torch.device
) -> torch.Tensor | None:
    """Convert an optional `actorder` permutation to contiguous int32 on `device`."""
    if index is None:
        return None
    if torch.is_tensor(index):
        return index.to(device=device, dtype=torch.int32).contiguous()
    return torch.tensor(index, device=device, dtype=torch.int32)


if HAS_TRITON:

    @triton.jit
    def _propagate_block_error(
        w_tile,
        col,
        q,
        j,
        rn,
        rk,
        mask_n,
        mask_m,
        W_ptr,
        Worig_ptr,
        Qout_ptr,
        Err_ptr,
        U_ptr,
        P_ptr,
        stride_wn,
        stride_wk,
        stride_won,
        stride_wok,
        stride_qn,
        stride_qk,
        stride_en,
        stride_ek,
        stride_un,
        stride_uk,
        stride_pn,
        stride_pk,
        MODE: tl.constexpr,
    ):
        """Store quantized column, record error, and update remaining columns in registers.

        Keeping `w_tile` in registers across all column iterations eliminates both
        the 128x global-memory read-modify-writes and any cross-warp coherence
        hazard between a 2D global store and the next column's 1D global load.
        """
        if MODE == 1:
            tl.store(Qout_ptr + rn * stride_qn + j * stride_qk, q, mask=mask_n)
            orig = tl.load(
                Worig_ptr + rn * stride_won + j * stride_wok, mask=mask_n, other=0.0
            ).to(tl.float32)
            err = orig - q
            tl.store(Err_ptr + rn * stride_en + j * stride_ek, err, mask=mask_n)
            mask_k = (rk < j) & mask_m
            u_row = tl.load(
                U_ptr + j * stride_un + rk * stride_uk, mask=mask_k, other=0.0
            ).to(tl.float32)
            return w_tile + err[:, None] * u_row[None, :]
        else:
            tl.store(W_ptr + rn * stride_wn + j * stride_wk, q, mask=mask_n)
            u_jj = tl.maximum(
                tl.load(U_ptr + j * stride_un + j * stride_uk).to(tl.float32), 1e-8
            )
            err = tl.div_rn(col - q, u_jj)
            tl.store(Err_ptr + rn * stride_en + j * stride_ek, err, mask=mask_n)
            mask_k = (rk > j) & mask_m
            u_row = tl.load(
                U_ptr + j * stride_un + rk * stride_uk, mask=mask_k, other=0.0
            ).to(tl.float32)
            return w_tile - err[:, None] * u_row[None, :]

    @triton.jit
    def _ptq_block_kernel(
        W_ptr,       # GPTQ/GPTAQ: in-place W1 [N, m]; LDLQ: target T1 [N, m] (updated in-place)
        Worig_ptr,   # LDLQ: original W1 [N, m]; GPTQ/GPTAQ: unused (same as W_ptr)
        Qout_ptr,    # LDLQ: output Q1 [N, m]; GPTQ/GPTAQ: unused (written into W_ptr)
        Err_ptr,     # output Err1 / E1 [N, m]
        Cols_ptr,    # GPTAQ: output Cols1 [N, m] (pre-quant column); else unused
        U_ptr,       # GPTQ/GPTAQ: U1 [m, m]; LDLQ: Lu1 [m, m]
        P_ptr,       # GPTAQ: P1 [m, m]; else unused
        S1_ptr,      # Uniform/FP8: scale [N] or [1]; NVFP4: total [N, B]; MXFP8: scale [N, B]
        S2_ptr,      # NVFP4/MXFP8: inv [N, B]; else unused
        ColIdx_ptr,  # int32 [m] original column indices when HAS_COL_IDX else unused
        N,
        M_COLS,
        I0,
        stride_wn,
        stride_wk,
        stride_won,
        stride_wok,
        stride_qn,
        stride_qk,
        stride_en,
        stride_ek,
        stride_cn,
        stride_ck,
        stride_un,
        stride_uk,
        stride_pn,
        stride_pk,
        stride_s1n,
        stride_s1b,
        stride_s2n,
        stride_s2b,
        MODE: tl.constexpr,        # 0=GPTQ/GPTAQ, 1=LDLQ
        QTYPE: tl.constexpr,       # 0=uniform_int, 1=nvfp4, 2=mxfp8, 3=fp8_e4m3, 4=fp8_e5m2
        QMIN: tl.constexpr,        # uniform_int min (-128 or -8)
        QMAX: tl.constexpr,        # uniform_int max (127 or 7)
        IS_SCALAR_SCALE: tl.constexpr,
        HAS_COL_IDX: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < N
        rk = tl.arange(0, BLOCK_COLS)
        mask_m = rk < M_COLS

        if QTYPE == 0 or QTYPE == 3 or QTYPE == 4:
            if IS_SCALAR_SCALE:
                s_row = tl.full((BLOCK_N,), tl.load(S1_ptr).to(tl.float32), dtype=tl.float32)
            else:
                s_row = tl.load(S1_ptr + rn, mask=mask_n, other=1.0).to(tl.float32)
        else:
            s_row = tl.zeros((BLOCK_N,), dtype=tl.float32)

        w_ptrs = W_ptr + rn[:, None] * stride_wn + rk[None, :] * stride_wk
        m2d = mask_n[:, None] & mask_m[None, :]
        w_tile = tl.load(w_ptrs, mask=m2d, other=0.0).to(tl.float32)

        for step in range(M_COLS):
            j = (M_COLS - 1 - step) if MODE == 1 else step
            col = tl.sum(tl.where(rk[None, :] == j, w_tile, 0.0), axis=1)

            if QTYPE == 0:
                s_safe = tl.where(s_row == 0.0, 1.0, s_row)
                q_int = tl.extra.libdevice.rint(tl.div_rn(col, s_safe))
                q_int = tl.minimum(tl.maximum(q_int, QMIN), QMAX)
                q = tl.where(s_row == 0.0, 0.0, q_int * s_row)
            elif QTYPE == 1:
                at = tl.load(ColIdx_ptr + j).to(tl.int32) if HAS_COL_IDX else (I0 + j)
                blk = at // 16
                tot = tl.load(
                    S1_ptr + rn * stride_s1n + blk * stride_s1b, mask=mask_n, other=0.0
                ).to(tl.float32)
                inv = tl.load(
                    S2_ptr + rn * stride_s2n + blk * stride_s2b, mask=mask_n, other=0.0
                ).to(tl.float32)
                x = col * inv
                ax = tl.abs(x)
                q_abs = tl.where(ax > 0.25, 0.5, 0.0)
                q_abs = tl.where(ax >= 0.75, 1.0, q_abs)
                q_abs = tl.where(ax > 1.25, 1.5, q_abs)
                q_abs = tl.where(ax >= 1.75, 2.0, q_abs)
                q_abs = tl.where(ax > 2.50, 3.0, q_abs)
                q_abs = tl.where(ax >= 3.50, 4.0, q_abs)
                q_abs = tl.where(ax > 5.00, 6.0, q_abs)
                q = tl.where(x < 0.0, -q_abs, q_abs) * tot
            elif QTYPE == 2:
                at = tl.load(ColIdx_ptr + j).to(tl.int32) if HAS_COL_IDX else (I0 + j)
                blk = at // 32
                s = tl.load(
                    S1_ptr + rn * stride_s1n + blk * stride_s1b, mask=mask_n, other=1.0
                ).to(tl.float32)
                inv = tl.load(
                    S2_ptr + rn * stride_s2n + blk * stride_s2b, mask=mask_n, other=1.0
                ).to(tl.float32)
                x = tl.minimum(tl.maximum(col * inv, -448.0), 448.0)
                q = x.to(tl.float8e4nv).to(tl.float32) * s
            elif QTYPE == 3:
                s_safe = tl.where(s_row == 0.0, 1.0, s_row)
                x = tl.minimum(tl.maximum(tl.div_rn(col, s_safe), -448.0), 448.0)
                q = tl.where(s_row == 0.0, 0.0, x.to(tl.float8e4nv).to(tl.float32) * s_row)
            else:
                s_safe = tl.where(s_row == 0.0, 1.0, s_row)
                x = tl.minimum(tl.maximum(tl.div_rn(col, s_safe), -57344.0), 57344.0)
                q = tl.where(s_row == 0.0, 0.0, x.to(tl.float8e5).to(tl.float32) * s_row)

            w_tile = _propagate_block_error(
                w_tile, col, q, j, rn, rk, mask_n, mask_m,
                W_ptr, Worig_ptr, Qout_ptr, Err_ptr, U_ptr, P_ptr,
                stride_wn, stride_wk, stride_won, stride_wok,
                stride_qn, stride_qk, stride_en, stride_ek,
                stride_un, stride_uk, stride_pn, stride_pk,
                MODE=MODE,
            )

    @triton.jit
    def _ptq_block_w4a8_kernel(
        W_ptr,
        Worig_ptr,
        Qout_ptr,
        Err_ptr,
        Cols_ptr,
        U_ptr,
        P_ptr,
        SRel_ptr,
        SCh_ptr,
        InvSCh_ptr,
        Cb_ptr,
        ColIdx_ptr,
        N,
        M_COLS,
        I0,
        GROUP_SIZE,
        N_LEVELS,
        stride_wn,
        stride_wk,
        stride_won,
        stride_wok,
        stride_qn,
        stride_qk,
        stride_en,
        stride_ek,
        stride_cn,
        stride_ck,
        stride_un,
        stride_uk,
        stride_pn,
        stride_pk,
        stride_srn,
        stride_srg,
        MODE: tl.constexpr,        # 0=GPTQ/GPTAQ, 1=LDLQ
        HAS_COL_IDX: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        L_PAD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < N
        rk = tl.arange(0, BLOCK_COLS)
        mask_m = rk < M_COLS
        rl = tl.arange(0, L_PAD)
        mask_l = rl < N_LEVELS

        cb = tl.load(Cb_ptr + rl, mask=mask_l, other=0.0).to(tl.float32)
        s_ch = tl.load(SCh_ptr + rn, mask=mask_n, other=1.0).to(tl.float32)
        inv_s_ch = tl.load(InvSCh_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)

        w_ptrs = W_ptr + rn[:, None] * stride_wn + rk[None, :] * stride_wk
        m2d = mask_n[:, None] & mask_m[None, :]
        w_tile = tl.load(w_ptrs, mask=m2d, other=0.0).to(tl.float32)

        for step in range(M_COLS):
            j = (M_COLS - 1 - step) if MODE == 1 else step
            col = tl.sum(tl.where(rk[None, :] == j, w_tile, 0.0), axis=1)

            at = tl.load(ColIdx_ptr + j).to(tl.int32) if HAS_COL_IDX else (I0 + j)
            g = at // GROUP_SIZE
            s_rel = tl.load(
                SRel_ptr + rn * stride_srn + g * stride_srg, mask=mask_n, other=0.0
            ).to(tl.float32)
            levels = tl.minimum(
                tl.maximum(tl.extra.libdevice.rint(s_rel[:, None] * cb[None, :]), -127.0),
                127.0,
            )
            scaled = col * inv_s_ch
            dists = tl.where(mask_l[None, :], tl.abs(scaled[:, None] - levels), 1e30)
            best_idx = tl.argmin(dists, axis=1)
            best_lvl = tl.sum(tl.where(rl[None, :] == best_idx[:, None], levels, 0.0), axis=1)
            q = best_lvl * s_ch

            w_tile = _propagate_block_error(
                w_tile, col, q, j, rn, rk, mask_n, mask_m,
                W_ptr, Worig_ptr, Qout_ptr, Err_ptr, U_ptr, P_ptr,
                stride_wn, stride_wk, stride_won, stride_wok,
                stride_qn, stride_qk, stride_en, stride_ek,
                stride_un, stride_uk, stride_pn, stride_pk,
                MODE=MODE,
            )


def prepare_triton_format(qtype, grid, n: int, device: torch.device) -> dict | None:
    """Return a Triton dispatch descriptor for `qtype`/`grid`, or None to use PyTorch."""
    if not triton_available(device):
        return None
    name = getattr(qtype, "name", "")
    if triton_kernel_failed(f"ptq_block:{name}"):
        return None
    if name in ("mxfp8", "float8_e4m3fn", "float8_e5m2") and not triton_fp8_supported(device):
        return None
    if name in ("int8_tensorwise", "convrot_w4a4"):
        if not torch.is_tensor(grid):
            return None
        s = grid.reshape(-1).to(device=device, dtype=torch.float32).contiguous()
        is_scalar = s.numel() == 1
        if not is_scalar and s.numel() != n:
            return None
        qmin, qmax = (-128.0, 127.0) if name == "int8_tensorwise" else (-8.0, 7.0)
        return {
            "kind": "standard",
            "name": name,
            "qtype": 0,
            "qmin": qmin,
            "qmax": qmax,
            "is_scalar": is_scalar,
            "s1": s,
            "s2": s,
        }
    if name == "nvfp4":
        if not isinstance(grid, dict) or "scale" not in grid or "block_scale" not in grid:
            return None
        if "_total" in grid and "_inv" in grid:
            tot = grid["_total"].to(device=device, dtype=torch.float32).contiguous()
            inv = grid["_inv"].to(device=device, dtype=torch.float32).contiguous()
        else:
            bs = grid["block_scale"][:n].to(device=device, dtype=torch.float32)
            tot = (grid["scale"].to(device=device, dtype=torch.float32) * bs).contiguous()
            inv = torch.where(tot == 0, torch.zeros_like(tot), tot.reciprocal()).contiguous()
        return {
            "kind": "standard",
            "name": name,
            "qtype": 1,
            "qmin": 0.0,
            "qmax": 0.0,
            "is_scalar": False,
            "s1": tot,
            "s2": inv,
        }
    if name == "mxfp8":
        if isinstance(grid, dict) and "scale" in grid and "inv" in grid:
            s = grid["scale"].to(device=device, dtype=torch.float32).contiguous()
            inv = grid["inv"].to(device=device, dtype=torch.float32).contiguous()
        elif torch.is_tensor(grid):
            exp = grid.to(device=device, dtype=torch.int32)
            s = torch.pow(2.0, (exp - 127).float()).contiguous()
            inv = torch.pow(2.0, (127 - exp).float()).contiguous()
        else:
            return None
        return {
            "kind": "standard",
            "name": name,
            "qtype": 2,
            "qmin": 0.0,
            "qmax": 0.0,
            "is_scalar": False,
            "s1": s,
            "s2": inv,
        }
    if name in ("float8_e4m3fn", "float8_e5m2"):
        if not torch.is_tensor(grid) or grid.numel() != 1:
            return None
        s = grid.reshape(1).to(device=device, dtype=torch.float32).contiguous()
        return {
            "kind": "standard",
            "name": name,
            "qtype": 3 if name == "float8_e4m3fn" else 4,
            "qmin": 0.0,
            "qmax": 0.0,
            "is_scalar": True,
            "s1": s,
            "s2": s,
        }
    if name in ("w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"):
        if not isinstance(grid, dict) or not {"s_rel", "s_channel", "codebook"} <= set(grid):
            return None
        cb = grid["codebook"].reshape(-1).to(device=device, dtype=torch.float32).contiguous()
        n_levels = cb.numel()
        if n_levels > 64:
            return None
        l_pad = max(8, 1 << (n_levels - 1).bit_length())
        s_rel = grid["s_rel"].to(device=device, dtype=torch.float32).contiguous()
        s_ch = grid["s_channel"].reshape(-1).to(device=device, dtype=torch.float32).contiguous()
        inv_s_ch = (
            grid["_inv_s_channel"].reshape(-1).to(device=device, dtype=torch.float32).contiguous()
            if "_inv_s_channel" in grid
            else torch.where(s_ch == 0, torch.zeros_like(s_ch), s_ch.reciprocal()).contiguous()
        )
        return {
            "kind": "w4a8",
            "name": name,
            "s_rel": s_rel,
            "s_ch": s_ch,
            "inv_s_ch": inv_s_ch,
            "cb": cb,
            "n_levels": n_levels,
            "l_pad": l_pad,
            "group_size": int(grid.get("group_size", 16)),
        }
    return None


def launch_ptq_block(
    desc: dict,
    *,
    mode: int,
    W1: torch.Tensor,
    Err1: torch.Tensor,
    U1: torch.Tensor,
    i0: int,
    Worig1: torch.Tensor | None = None,
    Q1: torch.Tensor | None = None,
    Cols1: torch.Tensor | None = None,
    P1: torch.Tensor | None = None,
    col_idx: torch.Tensor | None = None,
    layer: str = "",
) -> bool:
    """Run one fused PTQ block (`m <= 128` columns) in a single Triton launch.

    Returns True on success, or False if Triton compilation fails (in which case
    the caller should fall back to the PyTorch column loop).
    """
    n, m = W1.shape
    block_cols = max(16, 1 << (m - 1).bit_length())
    has_col_idx = col_idx is not None
    col_idx_t = col_idx if has_col_idx else U1
    worig_t = Worig1 if Worig1 is not None else W1
    q_t = Q1 if Q1 is not None else W1
    cols_t = Cols1 if Cols1 is not None else W1
    p_t = P1 if P1 is not None else U1

    try:
        if desc["kind"] == "standard":
            block_n = 32
            grid_dim = (triton.cdiv(n, block_n),)
            s1, s2 = desc["s1"], desc["s2"]
            s1_sn = s1.stride(0) if s1.ndim == 2 else 1
            s1_sb = s1.stride(1) if s1.ndim == 2 else 0
            s2_sn = s2.stride(0) if s2.ndim == 2 else 1
            s2_sb = s2.stride(1) if s2.ndim == 2 else 0
            _ptq_block_kernel[grid_dim](
                W1, worig_t, q_t, Err1, cols_t, U1, p_t, s1, s2, col_idx_t,
                n, m, i0,
                W1.stride(0), W1.stride(1),
                worig_t.stride(0), worig_t.stride(1),
                q_t.stride(0), q_t.stride(1),
                Err1.stride(0), Err1.stride(1),
                cols_t.stride(0), cols_t.stride(1),
                U1.stride(0), U1.stride(1),
                p_t.stride(0), p_t.stride(1),
                s1_sn, s1_sb, s2_sn, s2_sb,
                MODE=mode,
                QTYPE=desc["qtype"],
                QMIN=desc["qmin"],
                QMAX=desc["qmax"],
                IS_SCALAR_SCALE=desc["is_scalar"],
                HAS_COL_IDX=has_col_idx,
                BLOCK_COLS=block_cols,
                BLOCK_N=block_n,
                num_warps=4,
            )
        else:
            # w4a8 keeps [BLOCK_N, BLOCK_COLS] and [BLOCK_N, L_PAD] in registers
            l_pad = desc["l_pad"]
            block_n = 16
            grid_dim = (triton.cdiv(n, block_n),)
            s_rel = desc["s_rel"]
            _ptq_block_w4a8_kernel[grid_dim](
                W1, worig_t, q_t, Err1, cols_t, U1, p_t,
                s_rel, desc["s_ch"], desc["inv_s_ch"], desc["cb"], col_idx_t,
                n, m, i0, desc["group_size"], desc["n_levels"],
                W1.stride(0), W1.stride(1),
                worig_t.stride(0), worig_t.stride(1),
                q_t.stride(0), q_t.stride(1),
                Err1.stride(0), Err1.stride(1),
                cols_t.stride(0), cols_t.stride(1),
                U1.stride(0), U1.stride(1),
                p_t.stride(0), p_t.stride(1),
                s_rel.stride(0), s_rel.stride(1),
                MODE=mode,
                HAS_COL_IDX=has_col_idx,
                BLOCK_COLS=block_cols,
                BLOCK_N=block_n,
                L_PAD=l_pad,
                num_warps=4,
            )
    except Exception as exc:
        if not is_triton_compile_error(exc):
            raise
        fmt_name = str(desc.get("name") or desc.get("kind") or "unknown")
        mark_triton_kernel_failed(f"ptq_block:{fmt_name}")
        from ..algo.base import report_runtime_fallback

        report_runtime_fallback(
            "triton_compile",
            f"Triton PTQ kernel compile failed for {fmt_name} ({type(exc).__name__}) -> fallback: PyTorch column loop",
            layer=layer,
            max_immediate=1,
        )
        return False
    return True
