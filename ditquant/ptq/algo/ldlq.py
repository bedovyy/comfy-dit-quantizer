"""LDLQ (QuIP, Chee et al. 2023).

Follows the reference implementation in `Cornell-RelaxML/quip-sharp`
(`lib/algo/quip.py:LDLQ`): the columns are quantized **last to first**, and each
column's rounding error is fed back into the columns still ahead of it through
the block-normalized Cholesky factor of H.

    hatW_k = Q( W_k + (W_{k+1:} - hatW_{k+1:}) @ L[k+1:, k] )

QuIP uses a block-LDL with the block size of its codebook (4 for D4); our
`quantize_block` handles one column at a time, so the block size here is 1 and
the factor is the unit lower-triangular one.

`actorder` sorts the columns by ascending diag(H) before the loop: the loop
walks last-to-first, so the heaviest columns end up last in the permuted order
and are quantized first. The index handed to `quantize_block` stays the original
column, so a format's per-column scale still lines up.
"""
from __future__ import annotations

import torch

from ..block_diag import BlockDiagHessian, DiagHessian
from ..kernels.ptq_block import launch_ptq_block, perm_to_int32, prepare_triton_format
from .base import (
    Algorithm,
    BlockDiagFactor,
    DiagFactor,
    _damped_cholesky,
    _damped_cholesky_block_diag,
    actorder_perm,
    actorder_perm_block_diag,
    make_diag_factor,
    report_runtime_fallback,
    run_diag_factor,
    use_fp64_factor,
)


def _unit_lower(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
):
    """Unit lower-triangular factor of H = L D L^T (damped like GPTQ's factor)."""
    L = _damped_cholesky(H, damp, tries, force_fp64=force_fp64, layer=layer)
    # Clone diagonal before in-place division: `torch.diagonal(L)` views `L`.
    diag = torch.diagonal(L).clone()
    L.div_(diag.unsqueeze(0))
    L._ldlq_diag = diag.float()
    return L


def _unit_lower_block_diag(
    H_bd: BlockDiagHessian,
    damp: float,
    tries: int = 5,
    *,
    force_fp64: bool = False,
    layer: str = "",
) -> BlockDiagFactor:
    """Batched unit lower-triangular factor of block-diagonal H = L D L^T."""
    L_blocks, L_tail = _damped_cholesky_block_diag(
        H_bd, damp, tries, force_fp64=force_fp64, layer=layer
    )
    diag_parts: list[torch.Tensor] = []
    if L_blocks.shape[0] > 0:
        d_blk = L_blocks.diagonal(dim1=-2, dim2=-1).clone()
        L_blocks.div_(d_blk.unsqueeze(-2))
        diag_parts.append(d_blk.float().reshape(-1))
    if L_tail is not None:
        d_t = torch.diagonal(L_tail).clone()
        L_tail.div_(d_t.unsqueeze(0))
        diag_parts.append(d_t.float())
    diag = diag_parts[0] if len(diag_parts) == 1 else torch.cat(diag_parts, dim=0)
    return BlockDiagFactor(
        L_blocks.float(),
        None if L_tail is None else L_tail.float(),
        H_bd.block_size,
        H_bd.k,
        _ldlq_diag=diag,
    )


def _loop(
    W: torch.Tensor,
    Lu: torch.Tensor,
    index: torch.Tensor | list[int] | None,
    qtype,
    grid,
    block: int = 128,
    *,
    group_order: list[int] | None = None,
    layer: str = "",
) -> torch.Tensor:
    """Blocked QuIP LDLQ loop: quantize last column first, feed (W - hatW) back.

    Mathematically identical to the unblocked loop: `T` accumulates
    `sum_{j > k} (W_j - Q_j) * Lu[j, k]` block by block via BLAS-3 `addmm_`,
    while within each block columns update their predecessors in-block.
    `W` stays the original throughout; the error propagated is `W - Q`, not
    `T - Q`, matching QuIP's derivation.
    """
    n = W.shape[1]
    diag = getattr(Lu, "_ldlq_diag", None)
    Lu = Lu.to(device=W.device, dtype=W.dtype)
    if diag is not None:
        diag = diag.to(device=W.device, dtype=torch.float32)
    otfg = (
        qtype.on_the_fly_group_size(grid)
        if ((index is None or group_order is not None) and hasattr(qtype, "on_the_fly_group_size"))
        else None
    )
    if otfg is not None and (otfg <= 0 or n % otfg != 0):
        report_runtime_fallback(
            "fit_group_shape",
            f"in_features={n} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None
    if otfg is not None and group_order is not None and len(group_order) * otfg != n:
        report_runtime_fallback(
            "fit_group_shape",
            f"group_order size {len(group_order)}*{otfg} != {n} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None

    if otfg is not None:
        panel = max(otfg, (block // otfg) * otfg)
        if isinstance(grid, dict):
            for key in ("s_rel", "_total", "_inv"):
                if key in grid and torch.is_tensor(grid[key]):
                    grid[key] = grid[key].to(device=W.device, dtype=torch.float32).contiguous()
        desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if otfg <= 128 else None
        if desc is None and W.device.type == "cuda":
            reason = f"group_size={otfg} > 128" if otfg > 128 else "Triton unavailable/unsupported"
            report_runtime_fallback(
                "triton_ptq",
                f"Triton PTQ kernel skipped ({reason}) -> fallback: PyTorch column loop",
                layer=layer,
                max_immediate=1,
            )
        # Exact scalar LDLQ (QuIP Theorem 1) per-column weight: D_jj = L_jj^2.
        d_col = diag.pow(2).clamp_min(1e-12).contiguous() if diag is not None else None
        T = W.clone()
        Q = torch.empty_like(W)
        for i1 in range(n, 0, -panel):
            i0 = max(0, i1 - panel)
            m = i1 - i0
            T1 = T[:, i0:i1].contiguous()
            W1 = W[:, i0:i1].contiguous()
            Q1 = torch.empty_like(T1)
            E1 = torch.empty_like(T1)
            Lu1 = Lu[i0:i1, i0:i1].contiguous()
            for g_end in range(m, 0, -otfg):
                g_off = max(0, g_end - otfg)
                g_idx = (i0 + g_off) // otfg
                orig_g = group_order[g_idx] if group_order is not None else g_idx
                cw = d_col[i0 + g_off : i0 + g_end] if d_col is not None else None
                qtype.fit_group(T1[:, g_off:g_end], grid, orig_g, col_weight=cw)
                ran_triton = False
                if desc is not None:
                    if desc.get("kind") == "w4a8" and "s_rel" in grid:
                        desc["s_rel"] = grid["s_rel"]
                    elif desc.get("qtype") == 1 and "_total" in grid and "_inv" in grid:
                        desc["s1"] = grid["_total"]
                        desc["s2"] = grid["_inv"]
                    if launch_ptq_block(
                        desc,
                        mode=1,
                        W1=T1[:, g_off:g_end],
                        Worig1=W1[:, g_off:g_end],
                        Q1=Q1[:, g_off:g_end],
                        Err1=E1[:, g_off:g_end],
                        U1=Lu1[g_off:g_end, g_off:g_end],
                        i0=orig_g * otfg,
                        layer=layer,
                    ):
                        ran_triton = True
                    else:
                        desc = None
                if not ran_triton:
                    for j in range(g_end - 1, g_off - 1, -1):
                        q = qtype.quantize_block(T1[:, j], grid, orig_g * otfg + (j - g_off))
                        Q1[:, j] = q
                        err = W1[:, j] - q
                        E1[:, j] = err
                        if j > g_off:
                            T1[:, g_off:j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, g_off:j])
                if g_off > 0:
                    T1[:, :g_off].addmm_(E1[:, g_off:g_end], Lu1[g_off:g_end, :g_off])
            Q[:, i0:i1] = Q1
            if i0 > 0:
                T[:, :i0].addmm_(E1, Lu[i0:i1, :i0])
        return Q

    desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if block <= 128 else None
    if desc is None and W.device.type == "cuda":
        reason = f"block={block} > 128" if block > 128 else "Triton unavailable/unsupported"
        report_runtime_fallback(
            "triton_ptq",
            f"Triton PTQ kernel skipped ({reason}) -> fallback: PyTorch column loop",
            layer=layer,
            max_immediate=1,
        )
    if desc is not None:
        perm_i32 = perm_to_int32(index, W.device)
        idx_fallback = None
        T = W.clone()
        Q = torch.empty_like(W)
        for i1 in range(n, 0, -block):
            i0 = max(0, i1 - block)
            T1 = T[:, i0:i1].contiguous()
            W1 = W[:, i0:i1].contiguous()
            Q1 = torch.empty_like(T1)
            E1 = torch.empty_like(T1)
            Lu1 = Lu[i0:i1, i0:i1].contiguous()
            col_idx = None if perm_i32 is None else perm_i32[i0:i1]
            if desc is not None and launch_ptq_block(
                desc,
                mode=1,
                W1=T1,
                Worig1=W1,
                Q1=Q1,
                Err1=E1,
                U1=Lu1,
                i0=i0,
                col_idx=col_idx,
                layer=layer,
            ):
                Q[:, i0:i1] = Q1
            else:
                desc = None
                if idx_fallback is None:
                    idx_fallback = (
                        list(range(n))
                        if index is None
                        else (index.tolist() if torch.is_tensor(index) else list(index))
                    )
                m = i1 - i0
                for j in range(m - 1, -1, -1):
                    q = qtype.quantize_block(T1[:, j], grid, idx_fallback[i0 + j])
                    Q1[:, j] = q
                    err = W1[:, j] - q
                    E1[:, j] = err
                    if j > 0:
                        T1[:, :j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, :j])
                Q[:, i0:i1] = Q1
            if i0 > 0:
                T[:, :i0].addmm_(E1, Lu[i0:i1, :i0])
        return Q

    idx = (
        list(range(n))
        if index is None
        else (index.tolist() if torch.is_tensor(index) else list(index))
    )
    T = W.clone()
    Q = torch.empty_like(W)
    for i1 in range(n, 0, -block):
        i0 = max(0, i1 - block)
        m = i1 - i0
        T1 = T[:, i0:i1]
        W1 = W[:, i0:i1]
        Lu1 = Lu[i0:i1, i0:i1]
        E1 = torch.empty_like(T1)
        for j in range(m - 1, -1, -1):
            q = qtype.quantize_block(T1[:, j], grid, idx[i0 + j])
            Q[:, i0 + j] = q
            err = W1[:, j] - q
            E1[:, j] = err
            if j > 0:
                T1[:, :j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, :j])
        if i0 > 0:
            T[:, :i0].addmm_(E1, Lu[i0:i1, :i0])
    return Q


def _loop_block_diag(
    W: torch.Tensor,
    Lu_bd: BlockDiagFactor,
    index: torch.Tensor | list[int] | None,
    qtype,
    grid,
    block: int = 128,
    *,
    group_order: list[int] | None = None,
    layer: str = "",
) -> torch.Tensor:
    """Zero-cross-block LDLQ loop over a compact `BlockDiagFactor`.

    Mathematically identical to `_loop(W, Lu_bd.to_dense(), ...)` without
    allocating dense `[K, K]` factors or performing cross-block `addmm_` updates.
    """
    n = W.shape[1]
    Lu_bd = Lu_bd.to(device=W.device, dtype=W.dtype)
    diag = Lu_bd._ldlq_diag
    if diag is not None:
        diag = diag.to(device=W.device, dtype=torch.float32)

    otfg = (
        qtype.on_the_fly_group_size(grid)
        if ((index is None or group_order is not None) and hasattr(qtype, "on_the_fly_group_size"))
        else None
    )
    B = Lu_bd.block_size
    if otfg is not None and (
        otfg <= 0
        or n % otfg != 0
        or B % otfg != 0
        or (Lu_bd.tail is not None and Lu_bd.tail.shape[0] % otfg != 0)
    ):
        report_runtime_fallback(
            "fit_group_shape",
            f"in_features={n} / hessian_block={B} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None
    if otfg is not None and group_order is not None and len(group_order) * otfg != n:
        report_runtime_fallback(
            "fit_group_shape",
            f"group_order size {len(group_order)}*{otfg} != {n} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None

    block_slices: list[tuple[int, int, torch.Tensor]] = []
    for bi in range(Lu_bd.n_full):
        s = bi * B
        block_slices.append((s, s + B, Lu_bd.blocks[bi]))
    if Lu_bd.tail is not None:
        s = Lu_bd.n_full * B
        block_slices.append((s, n, Lu_bd.tail))

    Q = torch.empty_like(W)

    if otfg is not None:
        panel = max(otfg, (block // otfg) * otfg)
        if isinstance(grid, dict):
            for key in ("s_rel", "_total", "_inv"):
                if key in grid and torch.is_tensor(grid[key]):
                    grid[key] = grid[key].to(device=W.device, dtype=torch.float32).contiguous()
        desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if otfg <= 128 else None
        if desc is None and W.device.type == "cuda":
            reason = f"group_size={otfg} > 128" if otfg > 128 else "Triton unavailable/unsupported"
            report_runtime_fallback(
                "triton_ptq",
                f"Triton PTQ kernel skipped ({reason}) -> fallback: PyTorch column loop",
                layer=layer,
                max_immediate=1,
            )
        d_col = diag.pow(2).clamp_min(1e-12).contiguous() if diag is not None else None
        for b_start, b_end, Lu_b in block_slices:
            mb = b_end - b_start
            W_blk = W[:, b_start:b_end]
            T_blk = W_blk.clone()
            Q_blk = torch.empty_like(W_blk)
            for i1 in range(mb, 0, -panel):
                i0 = max(0, i1 - panel)
                m = i1 - i0
                T1 = T_blk[:, i0:i1].contiguous()
                W1 = W_blk[:, i0:i1].contiguous()
                Q1 = torch.empty_like(T1)
                E1 = torch.empty_like(T1)
                Lu1 = Lu_b[i0:i1, i0:i1].contiguous()
                for g_end in range(m, 0, -otfg):
                    g_off = max(0, g_end - otfg)
                    abs_off = b_start + i0 + g_off
                    g_idx = abs_off // otfg
                    orig_g = group_order[g_idx] if group_order is not None else g_idx
                    cw = d_col[abs_off : abs_off + (g_end - g_off)] if d_col is not None else None
                    qtype.fit_group(T1[:, g_off:g_end], grid, orig_g, col_weight=cw)
                    ran_triton = False
                    if desc is not None:
                        if desc.get("kind") == "w4a8" and "s_rel" in grid:
                            desc["s_rel"] = grid["s_rel"]
                        elif desc.get("qtype") == 1 and "_total" in grid and "_inv" in grid:
                            desc["s1"] = grid["_total"]
                            desc["s2"] = grid["_inv"]
                        if launch_ptq_block(
                            desc,
                            mode=1,
                            W1=T1[:, g_off:g_end],
                            Worig1=W1[:, g_off:g_end],
                            Q1=Q1[:, g_off:g_end],
                            Err1=E1[:, g_off:g_end],
                            U1=Lu1[g_off:g_end, g_off:g_end],
                            i0=orig_g * otfg,
                            layer=layer,
                        ):
                            ran_triton = True
                        else:
                            desc = None
                    if not ran_triton:
                        for j in range(g_end - 1, g_off - 1, -1):
                            q = qtype.quantize_block(T1[:, j], grid, orig_g * otfg + (j - g_off))
                            Q1[:, j] = q
                            err = W1[:, j] - q
                            E1[:, j] = err
                            if j > g_off:
                                T1[:, g_off:j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, g_off:j])
                    if g_off > 0:
                        T1[:, :g_off].addmm_(E1[:, g_off:g_end], Lu1[g_off:g_end, :g_off])
                Q_blk[:, i0:i1] = Q1
                if i0 > 0:
                    T_blk[:, :i0].addmm_(E1, Lu_b[i0:i1, :i0])
            Q[:, b_start:b_end] = Q_blk
        return Q

    desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if block <= 128 else None
    if desc is None and W.device.type == "cuda":
        reason = f"block={block} > 128" if block > 128 else "Triton unavailable/unsupported"
        report_runtime_fallback(
            "triton_ptq",
            f"Triton PTQ kernel skipped ({reason}) -> fallback: PyTorch column loop",
            layer=layer,
            max_immediate=1,
        )
    perm_i32 = perm_to_int32(index, W.device) if desc is not None else None
    idx_fallback = (
        None
        if desc is not None
        else (
            list(range(n))
            if index is None
            else (index.tolist() if torch.is_tensor(index) else list(index))
        )
    )
    for b_start, b_end, Lu_b in block_slices:
        mb = b_end - b_start
        W_blk = W[:, b_start:b_end]
        T_blk = W_blk.clone()
        Q_blk = torch.empty_like(W_blk)
        for i1 in range(mb, 0, -block):
            i0 = max(0, i1 - block)
            T1 = T_blk[:, i0:i1].contiguous()
            W1 = W_blk[:, i0:i1].contiguous()
            Q1 = torch.empty_like(T1)
            E1 = torch.empty_like(T1)
            Lu1 = Lu_b[i0:i1, i0:i1].contiguous()
            col_idx = None if perm_i32 is None else perm_i32[b_start + i0 : b_start + i1]
            if desc is not None and launch_ptq_block(
                desc,
                mode=1,
                W1=T1,
                Worig1=W1,
                Q1=Q1,
                Err1=E1,
                U1=Lu1,
                i0=b_start + i0,
                col_idx=col_idx,
                layer=layer,
            ):
                Q_blk[:, i0:i1] = Q1
            else:
                desc = None
                if idx_fallback is None:
                    idx_fallback = (
                        list(range(n))
                        if index is None
                        else (index.tolist() if torch.is_tensor(index) else list(index))
                    )
                m = i1 - i0
                for j in range(m - 1, -1, -1):
                    q = qtype.quantize_block(T1[:, j], grid, idx_fallback[b_start + i0 + j])
                    Q1[:, j] = q
                    err = W1[:, j] - q
                    E1[:, j] = err
                    if j > 0:
                        T1[:, :j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, :j])
                Q_blk[:, i0:i1] = Q1
            if i0 > 0:
                T_blk[:, :i0].addmm_(E1, Lu_b[i0:i1, :i0])
        Q[:, b_start:b_end] = Q_blk
    return Q


class LDLQ(Algorithm):
    name = "ldlq"
    family = "gptq"

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        actorder: bool | str = False,
        actorder_group: int | None = None,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.actorder = actorder
        self.actorder_group = actorder_group
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        if isinstance(H, DiagHessian):
            return make_diag_factor(H, self.damp, for_ldlq=True, layer=self.layer), None
        fp64 = use_fp64_factor(self.weight_dtype or w.dtype, self.compute_dtype)
        if isinstance(H, BlockDiagHessian):
            if (
                self.actorder == "group"
                and self.actorder_group is not None
                and self.actorder_group > 1
                and (H.block_size % self.actorder_group != 0 or H.rem % self.actorder_group != 0)
            ):
                report_runtime_fallback(
                    "actorder_group_shape",
                    f"in_features={k} / hessian_block={H.block_size} not divisible by group={self.actorder_group} -> fallback: within-block actorder (fit_group off)",
                    layer=self.layer,
                )
            H_p, perm = actorder_perm_block_diag(
                H, self.actorder, self.actorder_group, descending=False
            )
            Lu_bd = _unit_lower_block_diag(H_p, self.damp, force_fp64=fp64, layer=self.layer)
            return Lu_bd, perm
        # The loop walks last-to-first, so the heaviest columns/groups go last in
        # the permuted order and are quantized first.
        perm = actorder_perm(H, self.actorder, self.actorder_group, descending=False)
        if (
            self.actorder == "group"
            and self.actorder_group is not None
            and self.actorder_group > 1
            and k % self.actorder_group != 0
        ):
            report_runtime_fallback(
                "actorder_group_shape",
                f"in_features={k} not divisible by group={self.actorder_group} -> fallback: global actorder (fit_group off)",
                layer=self.layer,
            )
        if perm is not None:
            H = H[perm][:, perm]
        Lu = _unit_lower(H, self.damp, force_fp64=fp64, layer=self.layer)
        diag = getattr(Lu, "_ldlq_diag", None)
        Lu_f = Lu.float()
        if diag is not None:
            Lu_f._ldlq_diag = diag
        return Lu_f, perm

    def run(self, w, grid, qtype, state):
        Lu, perm = state
        W = w.detach().float().clone()
        if isinstance(Lu, DiagFactor):
            return run_diag_factor(W, Lu, qtype, grid).to(w.dtype)
        if isinstance(Lu, BlockDiagFactor):
            if perm is not None:
                g_order = getattr(perm, "_group_order", None)
                index = perm.to(W.device)
                W = W[:, index]
                Q = _loop_block_diag(
                    W, Lu, index, qtype, grid, block=self.block, group_order=g_order, layer=self.layer
                )
                out = torch.empty_like(Q)
                out[:, index] = Q
                Q = out
            else:
                Q = _loop_block_diag(W, Lu, None, qtype, grid, block=self.block, layer=self.layer)
            return Q.to(w.dtype)
        diag = getattr(Lu, "_ldlq_diag", None)
        Lu = Lu.to(device=W.device, dtype=W.dtype)
        if diag is not None:
            Lu._ldlq_diag = diag
        if perm is not None:
            g_order = getattr(perm, "_group_order", None)
            index = perm.to(W.device)
            W = W[:, index]
            Q = _loop(W, Lu, index, qtype, grid, block=self.block, group_order=g_order, layer=self.layer)
            out = torch.empty_like(Q)
            out[:, index] = Q
            Q = out
        else:
            Q = _loop(W, Lu, None, qtype, grid, block=self.block, layer=self.layer)
        return Q.to(w.dtype)
