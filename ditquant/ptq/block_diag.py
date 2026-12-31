"""Compact block-diagonal Hessian representation, storage packing, and linear algebra.

When `calibration.global.hessian_block` is set (e.g. `256`), the K x K input
Hessian is restricted to `ceil(K / B)` diagonal blocks of width `B` (with an
exact `rem x rem` tail block whenever `K % B != 0`). This reduces:
- Phase 0 GPU accumulator VRAM by ~8x–32x (fitting full-model calibration in
  1 pass even on 8–12 GiB GPUs),
- Phase 0 SYRK FLOPs by ~6x–22x,
- On-disk bundle size by ~18x–35x (`~266 MiB` FP32 / `~133 MiB` corr16 on Anima),
- Phase 1 ConvRot conjugation, Cholesky factorization, and LDLQ/GPTQ matmuls
  by ~8x–32x with zero dense K x K allocation.

Because ConvRot (`groupsize=256`) is block-diagonal with the same block width
`256`, `A^T H_bdiag A` commutes algebraically and stays block-diagonal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

CORR16_MAX = 32767.0
INV_CORR16_MAX = 1.0 / CORR16_MAX


def _tril_size_from_len(n: int) -> int:
    if n == 0:
        return 0
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    return k


def block_tril_len(k: int, block_size: int) -> int:
    """Exact 1-D packed lower-triangle element count for `k` under `block_size`."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    n_full, rem = divmod(int(k), int(block_size))
    return n_full * (block_size * (block_size + 1) // 2) + (rem * (rem + 1) // 2)


def block_tril_k_from_len(n: int, block_size: int) -> int:
    """Exact bijective inverse of `block_tril_len(k, block_size)` for all `k >= 0, B >= 1`.

    Because `rem < B` implies `rem*(rem+1)//2 < B*(B+1)//2`, `divmod(n, tri(B))`
    uniquely recovers `(n_full, tri(rem))` with zero extra metadata.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    tri_b = block_size * (block_size + 1) // 2
    n_full, rem_len = divmod(int(n), tri_b)
    rem = _tril_size_from_len(rem_len)
    if rem >= block_size:
        raise ValueError(f"packed block triangle len {n} invalid for block_size={block_size}")
    return n_full * block_size + rem


def block_diag_tile_size(block_size: int) -> int:
    """Triton SYRK tile width for block-diagonal accumulation (64 for B >= 64, 32 for B = 32)."""
    return 64 if block_size >= 64 else 32


def block_diag_tile_count(k: int, block_size: int) -> int:
    """Number of packed lower-triangular SYRK tiles across all diagonal blocks."""
    tile = block_diag_tile_size(block_size)
    t_per_blk = (block_size + tile - 1) // tile
    tri_per_blk = t_per_blk * (t_per_blk + 1) // 2
    n_blocks = (k + block_size - 1) // block_size
    return n_blocks * tri_per_blk


def block_diag_tile_bytes(k: int, block_size: int) -> int:
    """GPU VRAM bytes for Triton packed block-diagonal FP32 SYRK tiles."""
    tile = block_diag_tile_size(block_size)
    return block_diag_tile_count(k, block_size) * tile * tile * 4


def diag_bytes(k: int) -> int:
    """GPU/host/disk bytes for a 1-D FP32 diagonal Hessian vector `[k]`."""
    return int(k) * 4


def block_diag_dense_bytes(k: int, block_size: int) -> int:
    """GPU/host bytes for dense `[n_blocks, B, B]` FP32 block-diagonal accumulators."""
    eff_b = min(k, block_size)
    if k <= block_size:
        return eff_b * eff_b * 4
    n_blocks = (k + block_size - 1) // block_size
    return n_blocks * block_size * block_size * 4


@lru_cache(maxsize=16)
def _tril_coords(size: int, dev_str: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached `(rows, cols, diag_pos)` int64 index tensors for a `size x size` lower triangle."""
    dev = torch.device(dev_str)
    rows, cols = torch.tril_indices(size, size, device=dev)
    idx_d = torch.arange(size, device=dev, dtype=torch.int64)
    diag_pos = (idx_d * (idx_d + 3)) // 2
    return rows, cols, diag_pos


@dataclass
class BlockDiagHessian:
    """Compact block-diagonal symmetric PSD matrix `diag(H_0, ..., H_{M-1}[, H_tail])`.

    - `blocks`: `[n_full, B, B]` float tensor (may have `n_full == 0` when `k < B`).
    - `tail`: optional `[rem, rem]` float tensor when `rem = k % B > 0`.
    - `block_size`: nominal block width `B`.
    - `k`: total dimension `n_full * B + rem`.
    """

    blocks: torch.Tensor
    tail: torch.Tensor | None
    block_size: int
    k: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.k, self.k)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def device(self) -> torch.device:
        return self.blocks.device

    @property
    def dtype(self) -> torch.dtype:
        return self.blocks.dtype

    @property
    def n_full(self) -> int:
        return int(self.blocks.shape[0])

    @property
    def rem(self) -> int:
        return 0 if self.tail is None else int(self.tail.shape[0])

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        non_blocking: bool = False,
    ) -> BlockDiagHessian:
        b = self.blocks.to(device=device, dtype=dtype, non_blocking=non_blocking)
        t = (
            None
            if self.tail is None
            else self.tail.to(device=device, dtype=dtype, non_blocking=non_blocking)
        )
        return BlockDiagHessian(b, t, self.block_size, self.k)

    def float(self) -> BlockDiagHessian:
        if self.blocks.dtype == torch.float32 and (
            self.tail is None or self.tail.dtype == torch.float32
        ):
            return self
        return self.to(dtype=torch.float32)

    def symmetrize(self) -> BlockDiagHessian:
        b = 0.5 * (self.blocks + self.blocks.transpose(-1, -2))
        t = None if self.tail is None else 0.5 * (self.tail + self.tail.T)
        return BlockDiagHessian(b, t, self.block_size, self.k)

    def diagonal(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.n_full > 0:
            parts.append(self.blocks.diagonal(dim1=-2, dim2=-1).reshape(-1))
        if self.tail is not None:
            parts.append(self.tail.diagonal())
        if not parts:
            return torch.empty((0,), dtype=self.dtype, device=self.device)
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=0)

    def trace(self) -> torch.Tensor:
        return self.diagonal().sum()

    def scale_channels(self, pqs: torch.Tensor) -> BlockDiagHessian:
        """Compute exact `diag(pqs) H diag(pqs)` preserving block-diagonal layout."""
        pf = pqs.to(device=self.device, dtype=torch.float32)
        n_main = self.n_full * self.block_size
        if self.n_full > 0:
            pm = pf[:n_main].view(self.n_full, self.block_size)
            b = self.blocks.float() * pm[:, :, None] * pm[:, None, :]
        else:
            b = self.blocks.float()
        if self.tail is not None:
            pt = pf[n_main:]
            t = self.tail.float() * pt[:, None] * pt[None, :]
        else:
            t = None
        return BlockDiagHessian(b, t, self.block_size, self.k)

    def shrink(self, lam: float) -> BlockDiagHessian:
        """Correlation shrinkage `H^(lam) = (1 - lam) * H + lam * diag(diag(H))`.

        Preserves exact diagonal entries and PSD structure while damping noisy
        off-diagonal sample correlations. Returns a fresh tensor when `lam > 0`.
        """
        lam_f = float(lam)
        if lam_f <= 0.0:
            return self
        keep = max(0.0, 1.0 - lam_f)
        if self.n_full > 0:
            bf = self.blocks.float()
            diag_b = bf.diagonal(dim1=-2, dim2=-1)
            if keep == 0.0:
                b = torch.zeros_like(bf)
            else:
                b = bf * keep
            b.diagonal(dim1=-2, dim2=-1).copy_(diag_b)
        else:
            b = self.blocks.float()
        if self.tail is not None:
            tf = self.tail.float()
            diag_t = tf.diagonal()
            if keep == 0.0:
                t = torch.zeros_like(tf)
            else:
                t = tf * keep
            t.diagonal().copy_(diag_t)
        else:
            t = None
        return BlockDiagHessian(b, t, self.block_size, self.k)

    def promote_block_size(self, new_block_size: int) -> BlockDiagHessian:
        """Re-group blocks into a larger multiple `new_block_size` (exact zero off-subblocks)."""
        b_old = self.block_size
        if new_block_size == b_old:
            return self
        if new_block_size % b_old != 0 or self.k % new_block_size != 0 or self.tail is not None:
            return from_dense(self.to_dense(), new_block_size)
        ratio = new_block_size // b_old
        n_new = self.k // new_block_size
        out = torch.zeros(
            (n_new, new_block_size, new_block_size), dtype=self.blocks.dtype, device=self.device
        )
        src = self.blocks.view(n_new, ratio, b_old, b_old)
        for r in range(ratio):
            s = r * b_old
            out[:, s : s + b_old, s : s + b_old] = src[:, r]
        return BlockDiagHessian(out, None, new_block_size, self.k)

    def rotate_convrot(self, group_size: int) -> BlockDiagHessian | torch.Tensor:
        """Compute exact `A^T H A` for block-diagonal ConvRot `A = I_{k/g} ⊗ R_g`.

        - `g == B`: one batched matmul `R_g^T @ H_blocks @ R_g` (O(K * B^2)).
        - `g < B` with `B % g == 0`: exact sub-block conjugation inside `[n_full, B, B]`.
        - `g > B` with `g % B == 0` and `k % g == 0`: promotes to `block_size = g` and rotates.
        - Otherwise: falls back to dense `rotate_matrix(self.to_dense(), g)`.
        """
        from ..quant_type.base import convrot_block, rotate_matrix
        from .algo.base import no_tf32

        g = int(group_size)
        if self.k % g != 0:
            raise ValueError(f"in_features {self.k} must be divisible by convrot_groupsize {g}")
        B = self.block_size
        if g == B and self.tail is None:
            blk = convrot_block(g, device=self.device, dtype=torch.float32)
            with no_tf32(self.device):
                rot = blk.T @ self.blocks.float() @ blk
            return BlockDiagHessian(rot, None, B, self.k)
        if g < B and B % g == 0 and (self.tail is None or self.rem % g == 0):
            blk = convrot_block(g, device=self.device, dtype=torch.float32)
            m = B // g
            with no_tf32(self.device):
                if self.n_full > 0:
                    hf = self.blocks.float()
                    tmp = (hf.reshape(self.n_full, B, m, g) @ blk).reshape(self.n_full, m, g, B)
                    rot_b = (blk.T @ tmp).reshape(self.n_full, B, B)
                else:
                    rot_b = self.blocks.float()
                rot_t = None if self.tail is None else rotate_matrix(self.tail.float(), g)
            return BlockDiagHessian(rot_b, rot_t, B, self.k)
        if g > B and g % B == 0 and self.tail is None:
            promoted = self.promote_block_size(g)
            return promoted.rotate_convrot(g)
        return rotate_matrix(self.to_dense(), g)

    def extract_diag_blocks(self, sub: int = 16) -> torch.Tensor:
        """Extract `[ceil(K / sub), sub, sub]` diagonal sub-blocks (e.g. NVFP4 `sub=16`)."""
        B = self.block_size
        if B % sub == 0 and (self.tail is None or self.rem % sub == 0):
            parts: list[torch.Tensor] = []
            if self.n_full > 0:
                m = B // sub
                s0, s1, s2 = self.blocks.stride()
                view = self.blocks.as_strided(
                    size=(self.n_full, m, sub, sub),
                    stride=(s0, sub * (s1 + s2), s1, s2),
                )
                parts.append(view.reshape(self.n_full * m, sub, sub).float().contiguous())
            if self.tail is not None:
                mt = self.rem // sub
                s0, s1 = self.tail.stride()
                tview = self.tail.as_strided(
                    size=(mt, sub, sub),
                    stride=(sub * (s0 + s1), s0, s1),
                )
                parts.append(tview.float().contiguous())
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            zero_blk = out.abs().amax(dim=(1, 2)) == 0
            if bool(zero_blk.any()):
                out = out.clone()
                out[zero_blk] = torch.eye(sub, dtype=torch.float32, device=out.device)
            return out
        from .kernels.nvfp4_sweep import extract_diag_blocks as _dense_extract

        return _dense_extract(self.to_dense(), sub)

    def matmul_right(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact `x @ H` for 2-D `x` of shape `[N, K]` without dense `[K, K]`."""
        xf = x if x.dtype == torch.float32 else x.float()
        n = xf.shape[0]
        B = self.block_size
        n_main = self.n_full * B
        if self.tail is None:
            xm = xf.reshape(n, self.n_full, B).transpose(0, 1)  # [M, N, B]
            ym = torch.bmm(xm, self.blocks.to(device=xf.device, dtype=torch.float32))
            return ym.transpose(0, 1).reshape(n, n_main)
        out = torch.empty((n, self.k), dtype=torch.float32, device=xf.device)
        if self.n_full > 0:
            xm = xf[:, :n_main].reshape(n, self.n_full, B).transpose(0, 1)
            ym = torch.bmm(xm, self.blocks.to(device=xf.device, dtype=torch.float32))
            out[:, :n_main] = ym.transpose(0, 1).reshape(n, n_main)
        out[:, n_main:] = xf[:, n_main:] @ self.tail.to(device=xf.device, dtype=torch.float32)
        return out

    def to_dense(self) -> torch.Tensor:
        """Materialize full dense `[K, K]` FP32 matrix with exact zeros off-block."""
        out = torch.zeros((self.k, self.k), dtype=self.dtype, device=self.device)
        B = self.block_size
        for i in range(self.n_full):
            s = i * B
            out[s : s + B, s : s + B] = self.blocks[i]
        if self.tail is not None:
            s = self.n_full * B
            out[s:, s:] = self.tail
        return out


@dataclass
class DiagHessian:
    """Compact 1-D diagonal Hessian `H = diag(d)` (`calibration.global.hessian_block: "diag"`).

    Collects only per-channel input energy `d_j = sum_t x_{t,j}^2` (`K * 4` bytes
    per layer, zero 2-D SYRK). Under ConvRot (`groupsize=g`), `rotate_convrot(g)`
    produces the exact dense block-diagonal matrix `B^T diag(d_m) B` as a
    `BlockDiagHessian` for batched LDLQ/GPTQ; on unrotated formats (`nvfp4`,
    `mxfp8`, `float8_*`), `LDLQ`/`GPTQ` take the zero-Cholesky diagonal fast path.
    """

    diag: torch.Tensor

    @property
    def k(self) -> int:
        return int(self.diag.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        k = self.k
        return (k, k)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def device(self) -> torch.device:
        return self.diag.device

    @property
    def dtype(self) -> torch.dtype:
        return self.diag.dtype

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        non_blocking: bool = False,
    ) -> DiagHessian:
        return DiagHessian(self.diag.to(device=device, dtype=dtype, non_blocking=non_blocking))

    def float(self) -> DiagHessian:
        if self.diag.dtype == torch.float32:
            return self
        return DiagHessian(self.diag.float())

    def symmetrize(self) -> DiagHessian:
        return self

    def diagonal(self) -> torch.Tensor:
        return self.diag

    def trace(self) -> torch.Tensor:
        return self.diag.sum()

    def scale_channels(self, pqs: torch.Tensor) -> DiagHessian:
        """Compute exact `diag(pqs) diag(d) diag(pqs) = diag(d * pqs^2)`."""
        pf = pqs.to(device=self.device, dtype=torch.float32)
        return DiagHessian(self.diag.float() * pf * pf)

    def shrink(self, lam: float) -> DiagHessian:
        """No-op: a diagonal Hessian already has zero off-diagonal correlations."""
        return self

    def rotate_convrot(self, group_size: int) -> BlockDiagHessian:
        """Compute exact `A^T diag(d) A` as a `BlockDiagHessian` of width `group_size` in O(K * g^2)."""
        from ..quant_type.base import convrot_block
        from .algo.base import no_tf32

        g = int(group_size)
        k = self.k
        if k % g != 0:
            raise ValueError(f"in_features {k} must be divisible by convrot_groupsize {g}")
        blk = convrot_block(g, device=self.device, dtype=torch.float32)
        dm = self.diag.float().view(k // g, g)
        with no_tf32(self.device):
            blocks = (blk.T.unsqueeze(0) * dm.unsqueeze(1)) @ blk
        return BlockDiagHessian(blocks, None, g, k)

    def extract_diag_blocks(self, sub: int = 16) -> torch.Tensor:
        """Extract `[ceil(K / sub), sub, sub]` diagonal sub-blocks (e.g. NVFP4 `sub=16`)."""
        k = self.k
        rem = k % sub
        df = self.diag.float()
        if rem:
            df = torch.cat([df, torch.zeros(sub - rem, dtype=torch.float32, device=df.device)])
        d_blk = df.view(-1, sub)
        out = torch.diag_embed(d_blk)
        zero_blk = d_blk.abs().amax(dim=1) == 0
        if bool(zero_blk.any()):
            out = out.clone()
            out[zero_blk] = torch.eye(sub, dtype=torch.float32, device=out.device)
        return out

    def matmul_right(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact `x @ diag(d)` in O(N * K) with zero GEMM."""
        xf = x if x.dtype == torch.float32 else x.float()
        df = self.diag.to(device=xf.device, dtype=torch.float32)
        return xf * df.unsqueeze(0)

    def to_dense(self) -> torch.Tensor:
        """Materialize dense `[K, K]` diagonal matrix."""
        return torch.diag(self.diag)


def _oas_block_lambda(blocks: torch.Tensor, n_eff: float, max_lam: float) -> torch.Tensor:
    """Closed-form Oracle Approximating Shrinkage (OAS, Chen et al. 2010) on `[..., p, p]` correlation blocks."""
    p = float(blocks.shape[-1])
    if p <= 1.0:
        return torch.zeros(blocks.shape[:-2], dtype=torch.float32, device=blocks.device)
    bf = blocks.float()
    d = bf.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
    active = d > 0.0
    p_act = active.sum(dim=-1).float()
    p_eff = p_act.clamp_min(2.0)
    inv_sd = torch.where(active, d.clamp_min(1e-38).rsqrt(), torch.zeros_like(d))
    C = (bf * inv_sd.unsqueeze(-1) * inv_sd.unsqueeze(-2)).clamp(-1.0, 1.0)
    tr_c2 = (C * C).sum(dim=(-2, -1))
    off2 = (tr_c2 - p_act).clamp_min(1e-6)
    num = (1.0 - 2.0 / p_eff) * tr_c2 + p_eff * p_eff
    den = (float(n_eff) + 1.0 - 2.0 / p_eff) * off2
    lam = (num / den).clamp(0.0, float(max_lam))
    # Leave dead / single-active-channel blocks untouched.
    return torch.where(p_act <= 1.0, torch.zeros_like(lam), lam)


def auto_shrink_hessian(
    H: BlockDiagHessian | DiagHessian | torch.Tensor,
    *,
    n_prompts: int = 8,
    max_lam: float = 0.5,
):
    """Analytic per-block OAS correlation shrinkage (`calibration.ptq.hessian_shrinkage: "auto"`).

    Adapts shrinkage strength automatically per block from its sample off-diagonal
    correlation energy and calibration prompt count `n_prompts` (`n_eff = max(16, 32 * n_prompts)`):
    weakly correlated / under-sampled attention blocks receive stronger shrinkage
    (`~0.15–0.25` at 8p), while strongly structured MLP blocks stay light (`~0.02–0.06`),
    and all shrinkage naturally decays as `n_prompts` grows. Preserves exact diagonal
    entries, PSD structure, and commutes with diagonal AWQ scaling `pqs`.
    """
    if isinstance(H, DiagHessian):
        return H
    n_eff = max(16.0, 32.0 * max(1, int(n_prompts)))
    if isinstance(H, BlockDiagHessian):
        if H.n_full > 0:
            bf = H.blocks.float()
            diag_b = bf.diagonal(dim1=-2, dim2=-1)
            lam_b = _oas_block_lambda(bf, n_eff, max_lam)
            b_out = bf * (1.0 - lam_b)[:, None, None]
            b_out.diagonal(dim1=-2, dim2=-1).copy_(diag_b)
        else:
            b_out = H.blocks.float()
        if H.tail is not None:
            tf = H.tail.float()
            diag_t = tf.diagonal()
            lam_t = float(_oas_block_lambda(tf, n_eff, max_lam).item())
            t_out = tf * (1.0 - lam_t)
            t_out.diagonal().copy_(diag_t)
        else:
            t_out = None
        return BlockDiagHessian(b_out, t_out, H.block_size, H.k)
    hf = H.float()
    diag = hf.diagonal()
    lam = float(_oas_block_lambda(hf, n_eff, max_lam).item())
    if lam <= 0.0:
        return H
    out = hf * (1.0 - lam)
    out.diagonal().copy_(diag)
    return out


def shrink_hessian(
    H: BlockDiagHessian | DiagHessian | torch.Tensor,
    lam: float | str,
    *,
    n_prompts: int | None = None,
):
    """Apply correlation shrinkage `(1 - lam) * H + lam * diag(diag(H))` non-destructively.

    Accepts a float in `[0, 1]` (`0.0` is a zero-copy no-op) or `"auto"` for
    per-block analytic OAS shrinkage. Works uniformly on `BlockDiagHessian`,
    `DiagHessian`, and dense `[K, K]` tensors.
    """
    if isinstance(lam, str):
        if lam.strip().lower() == "auto":
            return auto_shrink_hessian(H, n_prompts=n_prompts if n_prompts is not None else 8)
        raise ValueError(f"unknown hessian_shrinkage mode {lam!r}")
    lam_f = float(lam)
    if lam_f <= 0.0:
        return H
    if hasattr(H, "shrink"):
        return H.shrink(lam_f)
    hf = H.float()
    diag = hf.diagonal()
    keep = max(0.0, 1.0 - lam_f)
    if keep == 0.0:
        out = torch.zeros_like(hf)
    else:
        out = hf * keep
    out.diagonal().copy_(diag)
    return out


def from_dense(H: torch.Tensor, block_size: int) -> BlockDiagHessian:
    """Slice a dense `[K, K]` tensor into a `BlockDiagHessian` of width `block_size`."""
    k = int(H.shape[0])
    n_full, rem = divmod(k, block_size)
    if n_full > 0:
        s0, s1 = H.stride(0), H.stride(1)
        view = H.as_strided(
            size=(n_full, block_size, block_size),
            stride=(block_size * (s0 + s1), s0, s1),
        )
        blocks = view.float().contiguous()
    else:
        blocks = torch.empty((0, block_size, block_size), dtype=torch.float32, device=H.device)
    tail = (
        H[n_full * block_size :, n_full * block_size :].float().contiguous()
        if rem > 0
        else None
    )
    return BlockDiagHessian(blocks, tail, int(block_size), k)


def pack_block_tril_1d(
    blocks: torch.Tensor,
    tail: torch.Tensor | None,
    k: int,
    block_size: int,
) -> torch.Tensor:
    """Pack `(blocks [n_full, B, B], tail [rem, rem])` into bijective 1-D FP32 lower triangles."""
    n_full, rem = divmod(k, block_size)
    dev = blocks.device
    parts: list[torch.Tensor] = []
    if n_full > 0:
        rows, cols, _ = _tril_coords(block_size, str(dev))
        parts.append(blocks[:n_full, rows, cols].float().reshape(-1))
    if rem > 0:
        assert tail is not None
        r_t, c_t, _ = _tril_coords(rem, str(dev))
        parts.append(tail[r_t, c_t].float().reshape(-1))
    if not parts:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=0).contiguous()


def pack_padded_blocks_tril_1d(buf: torch.Tensor, k: int, block_size: int) -> torch.Tensor:
    """Pack a padded `[ceil(k/B), B, B]` accumulator tensor directly to 1-D FP32 block triangles."""
    n_full, rem = divmod(k, block_size)
    blocks = buf[:n_full]
    tail = buf[n_full, :rem, :rem] if rem > 0 else None
    return pack_block_tril_1d(blocks, tail, k, block_size)


def pack_corr16_block_tril_1d(
    v: torch.Tensor,
    block_size: int,
    k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 1-D FP32 block lower triangles into `(corr_int16, diag_fp32)`."""
    n = v.numel()
    k_eff = block_tril_k_from_len(n, block_size) if k is None else int(k)
    if block_tril_len(k_eff, block_size) != n:
        raise ValueError(f"block triangle len {n} does not match k={k_eff}, B={block_size}")
    dev = v.device
    if k_eff == 0:
        return (
            torch.empty((0,), dtype=torch.int16, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )
    vf = v if v.dtype == torch.float32 else v.float()
    n_full, rem = divmod(k_eff, block_size)
    tri_b = block_size * (block_size + 1) // 2
    out = torch.empty((n,), dtype=torch.int16, device=dev)
    diag_parts: list[torch.Tensor] = []

    if n_full > 0:
        rows, cols, diag_pos = _tril_coords(block_size, str(dev))
        vb = vf[: n_full * tri_b].view(n_full, tri_b)
        db = vb[:, diag_pos].contiguous()
        diag_parts.append(db.reshape(-1))
        sd = db.clamp_min(0.0).sqrt()
        inv_sd = torch.where(sd > 0.0, 1.0 / sd.clamp_min(1e-38), torch.zeros_like(sd))
        corr = vb * (inv_sd[:, rows] * inv_sd[:, cols])
        corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr)).clamp_(-1.0, 1.0)
        scaled = corr.mul_(CORR16_MAX)
        q = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5)).to(
            torch.int16
        )
        q[:, diag_pos] = torch.where(
            db > 0.0,
            torch.tensor(32767, dtype=torch.int16, device=dev),
            torch.tensor(0, dtype=torch.int16, device=dev),
        )
        out[: n_full * tri_b] = q.reshape(-1)

    if rem > 0:
        r_t, c_t, d_t = _tril_coords(rem, str(dev))
        vt = vf[n_full * tri_b :]
        dt = vt[d_t].contiguous()
        diag_parts.append(dt)
        sd = dt.clamp_min(0.0).sqrt()
        inv_sd = torch.where(sd > 0.0, 1.0 / sd.clamp_min(1e-38), torch.zeros_like(sd))
        corr = vt * (inv_sd[r_t] * inv_sd[c_t])
        corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr)).clamp_(-1.0, 1.0)
        scaled = corr.mul_(CORR16_MAX)
        q = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5)).to(
            torch.int16
        )
        q[d_t] = torch.where(
            dt > 0.0,
            torch.tensor(32767, dtype=torch.int16, device=dev),
            torch.tensor(0, dtype=torch.int16, device=dev),
        )
        out[n_full * tri_b :] = q

    diag = diag_parts[0] if len(diag_parts) == 1 else torch.cat(diag_parts, dim=0)
    return out, diag


def unpack_corr16_block_tril_1d(
    corr: torch.Tensor,
    diag: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Decode 1-D `(corr_int16, diag_fp32)` block triangles to 1-D FP32 block triangles."""
    n = corr.numel()
    k = block_tril_k_from_len(n, block_size)
    dev = corr.device
    if k == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    df = diag.to(device=dev, dtype=torch.float32)
    if df.numel() != k:
        raise ValueError(f"corr16 diag length {df.numel()} does not match k={k}")
    n_full, rem = divmod(k, block_size)
    tri_b = block_size * (block_size + 1) // 2
    out = torch.empty((n,), dtype=torch.float32, device=dev)

    if n_full > 0:
        rows, cols, diag_pos = _tril_coords(block_size, str(dev))
        cb = corr[: n_full * tri_b].view(n_full, tri_b).float()
        db = df[: n_full * block_size].view(n_full, block_size)
        sd = db.clamp_min(0.0).sqrt()
        val = cb.mul_(INV_CORR16_MAX).mul_(sd[:, rows] * sd[:, cols])
        val[:, diag_pos] = db
        out[: n_full * tri_b] = val.reshape(-1)

    if rem > 0:
        r_t, c_t, d_t = _tril_coords(rem, str(dev))
        ct = corr[n_full * tri_b :].float()
        dt = df[n_full * block_size :]
        sd = dt.clamp_min(0.0).sqrt()
        val = ct.mul_(INV_CORR16_MAX).mul_(sd[r_t] * sd[c_t])
        val[d_t] = dt
        out[n_full * tri_b :] = val

    return out


def unpack_block_tril_1d(
    v: torch.Tensor,
    block_size: int,
    *,
    diag: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> BlockDiagHessian:
    """Unpack 1-D block lower triangles (`fp32`, `corr16`, or `fp16`) into `BlockDiagHessian`."""
    n = v.numel()
    k = block_tril_k_from_len(n, block_size)
    dev = v.device
    if diag is not None:
        vf = unpack_corr16_block_tril_1d(v, diag, block_size)
    else:
        vf = v.float()
        if scale is not None:
            vf = vf * scale.to(device=dev, dtype=torch.float32)

    n_full, rem = divmod(k, block_size)
    tri_b = block_size * (block_size + 1) // 2
    if n_full > 0:
        rows, cols, _ = _tril_coords(block_size, str(dev))
        vb = vf[: n_full * tri_b].view(n_full, tri_b)
        blocks = torch.zeros((n_full, block_size, block_size), dtype=torch.float32, device=dev)
        blocks[:, rows, cols] = vb
        blocks[:, cols, rows] = vb
    else:
        blocks = torch.empty((0, block_size, block_size), dtype=torch.float32, device=dev)

    tail: torch.Tensor | None = None
    if rem > 0:
        r_t, c_t, _ = _tril_coords(rem, str(dev))
        vt = vf[n_full * tri_b :]
        tail = torch.zeros((rem, rem), dtype=torch.float32, device=dev)
        tail[r_t, c_t] = vt
        tail[c_t, r_t] = vt
    return BlockDiagHessian(blocks, tail, int(block_size), k)


def project_dense_to_block_diag(H: torch.Tensor, block_size: int) -> BlockDiagHessian:
    """Slice exact `block_size × block_size` diagonal blocks from a dense `[K, K]` Hessian."""
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"expected square 2D Hessian, got {tuple(H.shape)}")
    k = int(H.shape[0])
    bs = int(block_size)
    n_full, rem = divmod(k, bs)
    hf = H.float()
    if n_full > 0:
        blocks = torch.stack(
            [hf[i * bs : (i + 1) * bs, i * bs : (i + 1) * bs] for i in range(n_full)],
            dim=0,
        ).contiguous()
    else:
        blocks = torch.empty((0, bs, bs), dtype=torch.float32, device=hf.device)
    tail = hf[n_full * bs :, n_full * bs :].contiguous() if rem > 0 else None
    return BlockDiagHessian(blocks, tail, bs, k)


def project_hessian(
    H: torch.Tensor | BlockDiagHessian | DiagHessian,
    target_block: int | str,
) -> BlockDiagHessian | DiagHessian:
    """Project a superior Hessian (`Full` or wider `BlockDiag`) down to `target_block` (`B` or `'diag'`)."""
    if target_block == "diag":
        if isinstance(H, DiagHessian):
            return H
        return DiagHessian(H.diagonal().float().contiguous())
    bs = int(target_block)
    if isinstance(H, BlockDiagHessian):
        if H.block_size == bs:
            return H
        if H.block_size < bs or H.block_size % bs != 0:
            raise ValueError(
                f"cannot project BlockDiagHessian(block_size={H.block_size}) to block_size={bs}"
            )
        sub = H.block_size // bs
        chunks: list[torch.Tensor] = []
        if H.n_full > 0:
            bf = H.blocks.float()
            for bi in range(H.n_full):
                blk = bf[bi]
                for si in range(sub):
                    chunks.append(blk[si * bs : (si + 1) * bs, si * bs : (si + 1) * bs])
        tail: torch.Tensor | None = None
        if H.tail is not None:
            t_proj = project_dense_to_block_diag(H.tail, bs)
            if t_proj.n_full > 0:
                chunks.extend(t_proj.blocks[i] for i in range(t_proj.n_full))
            tail = t_proj.tail
        blocks = (
            torch.stack(chunks, dim=0).contiguous()
            if chunks
            else torch.empty((0, bs, bs), dtype=torch.float32, device=H.device)
        )
        return BlockDiagHessian(blocks, tail, bs, H.k)
    if isinstance(H, DiagHessian):
        raise ValueError(f"cannot project DiagHessian upward to block_size={bs}")
    return project_dense_to_block_diag(H, bs)
