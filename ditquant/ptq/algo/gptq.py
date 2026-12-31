"""GPTQ (Frantar et al. 2022) over a fixed quantization grid.

The grid is fixed before the loop: `scale` comes from the caller and
`qtype.quantize_block` only maps values onto it, so the error feedback stays
consistent with what the checkpoint will store.
"""
from __future__ import annotations

import torch

from ..block_diag import BlockDiagHessian, DiagHessian
from ..kernels.ptq_block import launch_ptq_block, perm_to_int32, prepare_triton_format
from .base import (
    Algorithm,
    BlockDiagFactor,
    DiagFactor,
    actorder_perm,
    actorder_perm_block_diag,
    hessian_factor,
    hessian_factor_block_diag,
    make_diag_factor,
    report_runtime_fallback,
    run_diag_factor,
    use_fp64_factor,
)


def _loop(
    W: torch.Tensor,
    U: torch.Tensor,
    qtype,
    grid,
    block: int,
    carry: bool,
    index: torch.Tensor | list[int] | None = None,
    *,
    group_order: list[int] | None = None,
    layer: str = "",
) -> torch.Tensor:
    k = W.shape[1]
    U = U.to(device=W.device, dtype=W.dtype)
    otfg = (
        qtype.on_the_fly_group_size(grid)
        if ((index is None or group_order is not None) and hasattr(qtype, "on_the_fly_group_size"))
        else None
    )
    if otfg is not None and (otfg <= 0 or k % otfg != 0):
        report_runtime_fallback(
            "fit_group_shape",
            f"in_features={k} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None
    if otfg is not None and group_order is not None and len(group_order) * otfg != k:
        report_runtime_fallback(
            "fit_group_shape",
            f"group_order size {len(group_order)}*{otfg} != {k} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None

    if otfg is not None:
        # Panel-blocked on-the-fly group-scale fitting: keep outer panel wide
        # (e.g. 128 cols) for Tensor Core cross-panel addmm_, while refitting
        # each `otfg`-wide group's FP8 scale right when the loop reaches it.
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
        # Exact scalar GPTQ per-column compensated weight: D_jj = 1 / U_jj^2.
        d_col = U.diagonal().float().clamp_min(1e-8).pow(-2).contiguous()
        for i0 in range(0, k, panel):
            i1 = min(i0 + panel, k)
            m = i1 - i0
            W1 = W[:, i0:i1].contiguous()
            Err1 = torch.empty_like(W1)
            U1 = U[i0:i1, i0:i1].contiguous()
            U1_diag = None if desc is not None else U1.diagonal().clamp_min(1e-8)
            for g_off in range(0, m, otfg):
                g_end = min(g_off + otfg, m)
                g_idx = (i0 + g_off) // otfg
                orig_g = group_order[g_idx] if group_order is not None else g_idx
                qtype.fit_group(
                    W1[:, g_off:g_end],
                    grid,
                    orig_g,
                    col_weight=d_col[i0 + g_off : i0 + g_end],
                )
                ran_triton = False
                if desc is not None:
                    if desc.get("kind") == "w4a8" and "s_rel" in grid:
                        desc["s_rel"] = grid["s_rel"]
                    elif desc.get("qtype") == 1 and "_total" in grid and "_inv" in grid:
                        desc["s1"] = grid["_total"]
                        desc["s2"] = grid["_inv"]
                    if launch_ptq_block(
                        desc,
                        mode=0,
                        W1=W1[:, g_off:g_end],
                        Err1=Err1[:, g_off:g_end],
                        U1=U1[g_off:g_end, g_off:g_end],
                        i0=orig_g * otfg,
                        layer=layer,
                    ):
                        ran_triton = True
                    else:
                        desc = None
                        U1_diag = U1.diagonal().clamp_min(1e-8)
                if not ran_triton:
                    for j in range(g_off, g_end):
                        col = W1[:, j]
                        q = qtype.quantize_block(col, grid, orig_g * otfg + (j - g_off))
                        err = (col - q) / U1_diag[j]
                        Err1[:, j] = err
                        if j + 1 < g_end:
                            W1[:, j + 1 : g_end].addmm_(
                                err.unsqueeze(1), U1[j : j + 1, j + 1 : g_end], alpha=-1.0
                            )
                        W1[:, j] = q
                if g_end < m:
                    W1[:, g_end:].addmm_(
                        Err1[:, g_off:g_end], U1[g_off:g_end, g_end:], alpha=-1.0
                    )
            W[:, i0:i1] = W1
            if carry and i1 < k:
                W[:, i1:].addmm_(Err1, U[i0:i1, i1:], alpha=-1.0)
        return W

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
        for i0 in range(0, k, block):
            i1 = min(i0 + block, k)
            W1 = W[:, i0:i1].contiguous()
            Err1 = torch.empty_like(W1)
            U1 = U[i0:i1, i0:i1].contiguous()
            col_idx = None if perm_i32 is None else perm_i32[i0:i1]
            if desc is not None and launch_ptq_block(
                desc, mode=0, W1=W1, Err1=Err1, U1=U1, i0=i0, col_idx=col_idx, layer=layer
            ):
                W[:, i0:i1] = W1
            else:
                desc = None
                if idx_fallback is None and index is not None:
                    idx_fallback = index.tolist() if torch.is_tensor(index) else list(index)
                m = i1 - i0
                U1_diag = U1.diagonal().clamp_min(1e-8)
                for j in range(m):
                    col = W1[:, j]
                    at = (i0 + j) if idx_fallback is None else idx_fallback[i0 + j]
                    q = qtype.quantize_block(col, grid, at)
                    err = (col - q) / U1_diag[j]
                    Err1[:, j] = err
                    if j + 1 < m:
                        W1[:, j + 1 :].addmm_(err.unsqueeze(1), U1[j : j + 1, j + 1 :], alpha=-1.0)
                    W1[:, j] = q
                W[:, i0:i1] = W1
            if carry and i1 < k:
                W[:, i1:].addmm_(Err1, U[i0:i1, i1:], alpha=-1.0)
        return W

    # Convert permutation to a Python list once on the host so `index[i]` does
    # not force a GPU-CPU synchronization on every column.
    idx = None if index is None else (index.tolist() if torch.is_tensor(index) else list(index))
    for i0 in range(0, k, block):
        i1 = min(i0 + block, k)
        m = i1 - i0
        W1 = W[:, i0:i1].clone()
        Err1 = torch.empty_like(W1)
        U1 = U[i0:i1, i0:i1]
        U1_diag = U1.diagonal().clamp_min(1e-8)
        for j in range(m):
            col = W1[:, j]
            # With act-order the loop runs in a permuted column space, so the
            # index handed to the format has to be the original column: a
            # per-column scale must not move with the permutation.
            at = (i0 + j) if idx is None else idx[i0 + j]
            q = qtype.quantize_block(col, grid, at)
            err = (col - q) / U1_diag[j]
            Err1[:, j] = err
            if j + 1 < m:
                W1[:, j + 1 :].addmm_(err.unsqueeze(1), U1[j : j + 1, j + 1 :], alpha=-1.0)
            W1[:, j] = q
        W[:, i0:i1] = W1
        # The block's error also belongs to every column after it; without this
        # the compensation stops dead at the block edge and the algorithm is
        # block-local rather than GPTQ. It measured worse once (int8 39.5 ->
        # 33.8 dB) but that run divided by a dense inverse instead of the
        # triangular factor, so the term was steering the wrong way. With the
        # factor it is worth +1.42 dB at asym_w4a8_int8 (25/32 prompts, p=0.002) and
        # +0.62 dB at w4a4, and it is what llm-compressor's `bmm` term does.
        if carry and i1 < k:
            W[:, i1:].addmm_(Err1, U[i0:i1, i1:], alpha=-1.0)
    return W


def _loop_block_diag(
    W: torch.Tensor,
    U_bd: BlockDiagFactor,
    qtype,
    grid,
    block: int,
    carry: bool,
    index: torch.Tensor | list[int] | None = None,
    *,
    group_order: list[int] | None = None,
    layer: str = "",
) -> torch.Tensor:
    """Zero-cross-block GPTQ loop over a compact `BlockDiagFactor`."""
    k = W.shape[1]
    U_bd = U_bd.to(device=W.device, dtype=W.dtype)
    B = U_bd.block_size
    otfg = (
        qtype.on_the_fly_group_size(grid)
        if ((index is None or group_order is not None) and hasattr(qtype, "on_the_fly_group_size"))
        else None
    )
    if otfg is not None and (
        otfg <= 0
        or k % otfg != 0
        or B % otfg != 0
        or (U_bd.tail is not None and U_bd.tail.shape[0] % otfg != 0)
    ):
        report_runtime_fallback(
            "fit_group_shape",
            f"in_features={k} / hessian_block={B} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None
    if otfg is not None and group_order is not None and len(group_order) * otfg != k:
        report_runtime_fallback(
            "fit_group_shape",
            f"group_order size {len(group_order)}*{otfg} != {k} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        otfg = None

    block_slices: list[tuple[int, int, torch.Tensor]] = []
    for bi in range(U_bd.n_full):
        s = bi * B
        block_slices.append((s, s + B, U_bd.blocks[bi]))
    if U_bd.tail is not None:
        s = U_bd.n_full * B
        block_slices.append((s, k, U_bd.tail))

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
        d_col = U_bd.diagonal().float().clamp_min(1e-8).pow(-2).contiguous()
        for b_start, b_end, U_b in block_slices:
            mb = b_end - b_start
            W_blk = W[:, b_start:b_end]
            for i0 in range(0, mb, panel):
                i1 = min(i0 + panel, mb)
                m = i1 - i0
                W1 = W_blk[:, i0:i1].contiguous()
                Err1 = torch.empty_like(W1)
                U1 = U_b[i0:i1, i0:i1].contiguous()
                U1_diag = None if desc is not None else U1.diagonal().clamp_min(1e-8)
                for g_off in range(0, m, otfg):
                    g_end = min(g_off + otfg, m)
                    abs_off = b_start + i0 + g_off
                    g_idx = abs_off // otfg
                    orig_g = group_order[g_idx] if group_order is not None else g_idx
                    qtype.fit_group(
                        W1[:, g_off:g_end],
                        grid,
                        orig_g,
                        col_weight=d_col[abs_off : abs_off + (g_end - g_off)],
                    )
                    ran_triton = False
                    if desc is not None:
                        if desc.get("kind") == "w4a8" and "s_rel" in grid:
                            desc["s_rel"] = grid["s_rel"]
                        elif desc.get("qtype") == 1 and "_total" in grid and "_inv" in grid:
                            desc["s1"] = grid["_total"]
                            desc["s2"] = grid["_inv"]
                        if launch_ptq_block(
                            desc,
                            mode=0,
                            W1=W1[:, g_off:g_end],
                            Err1=Err1[:, g_off:g_end],
                            U1=U1[g_off:g_end, g_off:g_end],
                            i0=orig_g * otfg,
                            layer=layer,
                        ):
                            ran_triton = True
                        else:
                            desc = None
                            U1_diag = U1.diagonal().clamp_min(1e-8)
                    if not ran_triton:
                        for j in range(g_off, g_end):
                            col = W1[:, j]
                            q = qtype.quantize_block(col, grid, orig_g * otfg + (j - g_off))
                            err = (col - q) / U1_diag[j]
                            Err1[:, j] = err
                            if j + 1 < g_end:
                                W1[:, j + 1 : g_end].addmm_(
                                    err.unsqueeze(1), U1[j : j + 1, j + 1 : g_end], alpha=-1.0
                                )
                            W1[:, j] = q
                    if g_end < m:
                        W1[:, g_end:].addmm_(
                            Err1[:, g_off:g_end], U1[g_off:g_end, g_end:], alpha=-1.0
                        )
                W_blk[:, i0:i1] = W1
                if carry and i1 < mb:
                    W_blk[:, i1:].addmm_(Err1, U_b[i0:i1, i1:], alpha=-1.0)
        return W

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
            None
            if index is None
            else (index.tolist() if torch.is_tensor(index) else list(index))
        )
    )
    for b_start, b_end, U_b in block_slices:
        mb = b_end - b_start
        W_blk = W[:, b_start:b_end]
        for i0 in range(0, mb, block):
            i1 = min(i0 + block, mb)
            W1 = W_blk[:, i0:i1].contiguous()
            Err1 = torch.empty_like(W1)
            U1 = U_b[i0:i1, i0:i1].contiguous()
            col_idx = None if perm_i32 is None else perm_i32[b_start + i0 : b_start + i1]
            if desc is not None and launch_ptq_block(
                desc, mode=0, W1=W1, Err1=Err1, U1=U1, i0=b_start + i0, col_idx=col_idx, layer=layer
            ):
                W_blk[:, i0:i1] = W1
            else:
                desc = None
                if idx_fallback is None and index is not None:
                    idx_fallback = index.tolist() if torch.is_tensor(index) else list(index)
                m = i1 - i0
                U1_diag = U1.diagonal().clamp_min(1e-8)
                for j in range(m):
                    col = W1[:, j]
                    at = (b_start + i0 + j) if idx_fallback is None else idx_fallback[b_start + i0 + j]
                    q = qtype.quantize_block(col, grid, at)
                    err = (col - q) / U1_diag[j]
                    Err1[:, j] = err
                    if j + 1 < m:
                        W1[:, j + 1 :].addmm_(err.unsqueeze(1), U1[j : j + 1, j + 1 :], alpha=-1.0)
                    W1[:, j] = q
                W_blk[:, i0:i1] = W1
            if carry and i1 < mb:
                W_blk[:, i1:].addmm_(Err1, U_b[i0:i1, i1:], alpha=-1.0)
    return W


class GPTQ(Algorithm):
    name = "gptq"
    family = "gptq"

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        carry: bool = True,
        actorder: bool | str = False,
        actorder_group: int | None = None,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.carry = carry
        self.actorder = actorder
        self.actorder_group = actorder_group
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        if isinstance(H, DiagHessian):
            return make_diag_factor(H, self.damp, for_ldlq=False, layer=self.layer), None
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
                H, self.actorder, self.actorder_group, descending=True
            )
            return hessian_factor_block_diag(H_p, self.damp, force_fp64=fp64, layer=self.layer), perm
        perm = actorder_perm(H, self.actorder, self.actorder_group, descending=True)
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
        return hessian_factor(H, self.damp, force_fp64=fp64, layer=self.layer), perm

    def run(self, w, grid, qtype, state):
        U, perm = state
        W = w.detach().float().clone()
        if isinstance(U, DiagFactor):
            return run_diag_factor(W, U, qtype, grid).to(w.dtype)
        if isinstance(U, BlockDiagFactor):
            if perm is None:
                out = _loop_block_diag(W, U, qtype, grid, self.block, self.carry, layer=self.layer)
                return out.to(w.dtype)
            g_order = getattr(perm, "_group_order", None)
            idx = perm.to(W.device)
            permuted = _loop_block_diag(
                W[:, idx].clone(), U, qtype, grid, self.block, self.carry, idx, group_order=g_order, layer=self.layer
            )
            full = torch.empty_like(permuted)
            full[:, idx] = permuted
            return full.to(w.dtype)
        if perm is None:
            out = _loop(W, U, qtype, grid, self.block, self.carry, layer=self.layer)
            return out.to(w.dtype)
        g_order = getattr(perm, "_group_order", None)
        idx = perm.to(W.device)
        permuted = _loop(
            W[:, idx].clone(), U, qtype, grid, self.block, self.carry, idx, group_order=g_order, layer=self.layer
        )
        full = torch.empty_like(permuted)
        full[:, idx] = permuted
        return full.to(w.dtype)


def gptq(
    w: torch.Tensor,
    H: torch.Tensor,
    qtype,
    grid,
    *,
    block: int = 128,
    damp: float = 0.01,
    carry: bool = True,
    quiet: bool = False,
    compute_dtype: str = "auto",
) -> torch.Tensor:
    """One-shot GPTQ: the class above, prepare and run in one call."""
    W = w.detach().float().clone()
    k = W.shape[1]
    if H.shape != (k, k):
        raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
    U = hessian_factor(H, damp, force_fp64=use_fp64_factor(w.dtype, compute_dtype))
    return _loop(W, U, qtype, grid, block, carry).to(w.dtype)
