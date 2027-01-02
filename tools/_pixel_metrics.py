"""Shared fast GPU pixel-metric engine & async PNG writer for `tools/`.

Key speedups over calling `torchmetrics` naively per image pair:
1. Persistent `DISTSNetwork` on GPU: `torchmetrics 1.8.x`'s `Dists.update()`
   re-instantiates `DISTSNetwork()` (reloading VGG16 from disk and copying it
   to CUDA!) on every single image pair. Keeping one persistent module cuts
   per-pair time by ~27x with bit-exact outputs.
2. Reference feature caching (`encode_ref`): when scoring N candidate models
   against one reference image, AlexNet (LPIPS) and VGG16 (DISTS) run once on
   the reference per sample instead of N times.
3. Zero-cost localized collapse metric (`px_lpips_patch`): reuses the exact
   same AlexNet layer diffs already computed for `px_lpips` to find the worst
   local 1/4 x 1/4 patch (e.g. 256x256 on 1024px) via a 64x64 spatial map
   (< 0.1 ms, zero extra weights or backbone calls).
4. GPU uint8 conversion + async threaded PNG compression so Pillow zlib never
   stalls GPU decoding/metrics.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

ALL_PIXEL_METRICS = (
    "px_psnr",
    "px_ssim",
    "px_ms_ssim",
    "px_lpips",
    "px_lpips_patch",
    "px_dists",
    "px_cos",
)
PERCEPTUAL_METRICS = frozenset({"px_lpips", "px_lpips_patch", "px_dists"})
TORCHMETRICS_METRICS = frozenset({"px_ssim", "px_ms_ssim"})


@dataclass
class RefFeatures:
    """Cached reference-image (or multi-frame `[K, 3, H, W]`) features reused across candidates."""

    a_flat: torch.Tensor | None = None
    a_norm: torch.Tensor | None = None
    lpips_feats: list[torch.Tensor] | None = None
    dists_feats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None


@contextmanager
def _allow_torchmetrics_legacy_load():
    """Allow `torchmetrics` to load its bundled pre-PyTorch-1.6 LPIPS/DISTS `.pth` weights.

    PyTorch >= 2.6 changed `torch.load` default `weights_only=True`, which rejects the
    legacy non-zipfile `.pth` checkpoints bundled inside `torchmetrics` itself. This
    helper scopes `weights_only=False` strictly to files inside the `torchmetrics`
    package directory and restores `torch.load` immediately on exit.
    """
    orig_load = torch.load
    tm_root: str | None = None
    try:
        import torchmetrics as _tm

        tm_file = getattr(_tm, "__file__", None)
        if tm_file:
            tm_root = str(Path(tm_file).resolve().parent)
    except Exception:
        tm_root = None

    def _wrapped(f, *args, **kwargs):
        if "weights_only" not in kwargs and tm_root is not None and isinstance(f, (str, os.PathLike)):
            try:
                p = str(Path(f).resolve())
                if p.startswith(tm_root + os.sep) or p == tm_root:
                    kwargs["weights_only"] = False
            except Exception:
                pass
        return orig_load(f, *args, **kwargs)

    torch.load = _wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = orig_load  # type: ignore[assignment]


class PixelMetricEngine:
    """Persistent GPU/CPU pixel metrics with reference feature caching."""

    def __init__(self, keys: Iterable[str], device: torch.device | str):
        self.keys = list(keys)
        self.device = torch.device(device)
        self._ssim = None
        self._ms_ssim = None
        self._lpips_net = None
        self._dists_net = None
        self._dists_alpha: tuple[torch.Tensor, ...] | None = None
        self._dists_beta: tuple[torch.Tensor, ...] | None = None

        want = set(self.keys)
        if "px_ssim" in want or "px_ms_ssim" in want:
            from torchmetrics.image import (
                MultiScaleStructuralSimilarityIndexMeasure as MsSsim,
            )
            from torchmetrics.image import (
                StructuralSimilarityIndexMeasure as Ssim,
            )

            if "px_ssim" in want:
                self._ssim = Ssim(data_range=1.0).to(self.device).eval()
            if "px_ms_ssim" in want:
                self._ms_ssim = MsSsim(data_range=1.0).to(self.device).eval()

        if "px_lpips" in want or "px_lpips_patch" in want:
            from torchmetrics.image import LearnedPerceptualImagePatchSimilarity as Lpips

            with _allow_torchmetrics_legacy_load():
                lp = Lpips(net_type="alex", normalize=True).to(self.device).eval()
            lp.net.to(self.device).eval()
            self._lpips_net = lp.net

        if "px_dists" in want:
            from torchmetrics.functional.image.dists import DISTSNetwork

            with _allow_torchmetrics_legacy_load():
                net = DISTSNetwork().to(self.device).eval()
            w_sum = net.alpha.sum() + net.beta.sum()
            self._dists_alpha = tuple(torch.split(net.alpha / w_sum, net.chns, dim=1))
            self._dists_beta = tuple(torch.split(net.beta / w_sum, net.chns, dim=1))
            self._dists_net = net

    _MICRO_BATCH = 4

    @torch.inference_mode()
    def encode_ref(self, a: torch.Tensor) -> RefFeatures:
        """Precompute backbone features of reference `a` (`[K, 3, H, W]` in `[0, 1]`)."""
        ref = RefFeatures()
        k_tot = int(a.shape[0])
        if "px_cos" in self.keys:
            fa = a.double().flatten(1)
            ref.a_flat = fa
            ref.a_norm = fa.norm(dim=1)
        if self._lpips_net is not None:
            if k_tot <= self._MICRO_BATCH:
                a_in = self._lpips_net.scaling_layer(a * 2.0 - 1.0)
                outs = self._lpips_net.net(a_in)
                ref.lpips_feats = [F.normalize(f, p=2, dim=1, eps=1e-10) for f in outs]
            else:
                acc_lp: list[list[torch.Tensor]] | None = None
                for i in range(0, k_tot, self._MICRO_BATCH):
                    a_in = self._lpips_net.scaling_layer(a[i : i + self._MICRO_BATCH] * 2.0 - 1.0)
                    outs = self._lpips_net.net(a_in)
                    normed = [F.normalize(f, p=2, dim=1, eps=1e-10) for f in outs]
                    if acc_lp is None:
                        acc_lp = [[t] for t in normed]
                    else:
                        for lst, t in zip(acc_lp, normed):
                            lst.append(t)
                ref.lpips_feats = [torch.cat(lst, dim=0) for lst in (acc_lp or [])]
        if self._dists_net is not None:
            if k_tot <= self._MICRO_BATCH:
                feats = self._dists_net.forward_once(a)
                cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for fx in feats:
                    xm = fx.mean([2, 3], keepdim=True)
                    xv = (fx - xm).pow(2).mean([2, 3], keepdim=True)
                    cached.append((fx, xm, xv))
                ref.dists_feats = cached
            else:
                acc_d: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] | None = None
                for i in range(0, k_tot, self._MICRO_BATCH):
                    feats = self._dists_net.forward_once(a[i : i + self._MICRO_BATCH])
                    chunk_d = []
                    for fx in feats:
                        xm = fx.mean([2, 3], keepdim=True)
                        xv = (fx - xm).pow(2).mean([2, 3], keepdim=True)
                        chunk_d.append((fx, xm, xv))
                    if acc_d is None:
                        acc_d = [[t] for t in chunk_d]
                    else:
                        for lst, t in zip(acc_d, chunk_d):
                            lst.append(t)
                ref.dists_feats = [
                    (
                        torch.cat([x[0] for x in lst], dim=0),
                        torch.cat([x[1] for x in lst], dim=0),
                        torch.cat([x[2] for x in lst], dim=0),
                    )
                    for lst in (acc_d or [])
                ]
        return ref

    @torch.inference_mode()
    def score(
        self, a: torch.Tensor, b: torch.Tensor, ref: RefFeatures | None = None
    ) -> dict[str, float]:
        """Compute all active pixel metrics for `b` vs `a` (`[K, 3, H, W]` in `[0, 1]`)."""
        if ref is None:
            ref = self.encode_ref(a)
        out: dict[str, float] = {}
        want = set(self.keys)
        k_tot = int(b.shape[0])

        if "px_psnr" in want:
            mse_f = (b.float() - a.float()).pow(2).mean(dim=(1, 2, 3))
            psnr_f = torch.where(
                mse_f <= 0.0,
                torch.full_like(mse_f, 99.0),
                -10.0 * torch.log10(mse_f.clamp_min(1e-30)),
            )
            out["px_psnr"] = float(psnr_f.mean())

        if self._ssim is not None:
            for i in range(0, k_tot, self._MICRO_BATCH):
                self._ssim.update(b[i : i + self._MICRO_BATCH], a[i : i + self._MICRO_BATCH])
            out["px_ssim"] = float(self._ssim.compute())
            self._ssim.reset()

        if self._ms_ssim is not None:
            for i in range(0, k_tot, self._MICRO_BATCH):
                self._ms_ssim.update(b[i : i + self._MICRO_BATCH], a[i : i + self._MICRO_BATCH])
            out["px_ms_ssim"] = float(self._ms_ssim.compute())
            self._ms_ssim.reset()

        if self._lpips_net is not None and ref.lpips_feats is not None:
            want_patch = "px_lpips_patch" in want
            lp_sum = 0.0
            patch_max: float | None = None
            for i in range(0, k_tot, self._MICRO_BATCH):
                j = min(k_tot, i + self._MICRO_BATCH)
                n_c = j - i
                b_in = self._lpips_net.scaling_layer(b[i:j] * 2.0 - 1.0)
                outs_b = self._lpips_net.net(b_in)
                val_lp: torch.Tensor | None = None
                smap: torch.Tensor | None = None
                for kk in range(self._lpips_net.L):
                    fb = F.normalize(outs_b[kk], p=2, dim=1, eps=1e-10)
                    d = self._lpips_net.lins[kk]((ref.lpips_feats[kk][i:j] - fb).pow(2))
                    layer_mean = d.mean()
                    val_lp = layer_mean if val_lp is None else (val_lp + layer_mean)
                    if want_patch:
                        up = F.interpolate(d, size=(64, 64), mode="bilinear", align_corners=False)
                        smap = up if smap is None else (smap + up)
                if val_lp is not None:
                    lp_sum += float(val_lp) * n_c
                if want_patch and smap is not None:
                    c_max = float(F.avg_pool2d(smap, kernel_size=16, stride=4).max())
                    patch_max = c_max if patch_max is None else max(patch_max, c_max)
            if "px_lpips" in want:
                out["px_lpips"] = lp_sum / max(1, k_tot)
            if want_patch and patch_max is not None:
                # Worst 1/4 x 1/4 window (256x256 on 1024px) catches localized face/eye/hand collapse.
                out["px_lpips_patch"] = patch_max

        if self._dists_net is not None and ref.dists_feats is not None:
            assert self._dists_alpha is not None and self._dists_beta is not None
            dists_sum = 0.0
            c1, c2 = 1e-6, 1e-6
            for i in range(0, k_tot, self._MICRO_BATCH):
                j = min(k_tot, i + self._MICRO_BATCH)
                n_c = j - i
                feats_b = self._dists_net.forward_once(b[i:j])
                dist1 = torch.tensor(0.0, device=self.device)
                dist2 = torch.tensor(0.0, device=self.device)
                for (fx_all, xm_all, xv_all), fy, ak, bk in zip(
                    ref.dists_feats, feats_b, self._dists_alpha, self._dists_beta
                ):
                    fx = fx_all[i:j]
                    xm = xm_all[i:j]
                    xv = xv_all[i:j]
                    ym = fy.mean([2, 3], keepdim=True)
                    s1 = (2.0 * xm * ym + c1) / (xm.pow(2) + ym.pow(2) + c1)
                    dist1 = dist1 + (ak * s1).sum(1, keepdim=True)
                    yv = (fy - ym).pow(2).mean([2, 3], keepdim=True)
                    xy_cov = (fx * fy).mean([2, 3], keepdim=True) - xm * ym
                    s2 = (2.0 * xy_cov + c2) / (xv + yv + c2)
                    dist2 = dist2 + (bk * s2).sum(1, keepdim=True)
                dists_sum += float((1.0 - (dist1 + dist2)).mean()) * n_c
            out["px_dists"] = dists_sum / max(1, k_tot)

        if "px_cos" in want and ref.a_flat is not None and ref.a_norm is not None:
            fb = b.double().flatten(1)
            dots = (ref.a_flat * fb).sum(dim=1)
            cos_f = dots / (ref.a_norm * fb.norm(dim=1) + 1e-30)
            out["px_cos"] = float(cos_f.mean())

        return out


def _install_metrics_hint() -> str:
    if importlib.util.find_spec("torchvision") is not None:
        return "install torchmetrics for full pixel metrics"
    return "install torchmetrics torchvision for full pixel metrics"


def build_engine_with_fallback(
    keys: Iterable[str], device: torch.device | str
) -> tuple[list[str], PixelMetricEngine]:
    """Build `PixelMetricEngine` once on `device`, degrading gracefully if optional deps are absent.

    Order: full requested metrics -> drop perceptual (`lpips`/`dists`) -> drop
    `torchmetrics` (`ssim`/`ms_ssim`, leaving pure-PyTorch `px_psnr` / `px_cos`).
    """
    active = list(keys)
    perceptual = [k for k in active if k in PERCEPTUAL_METRICS]
    base_keys = [k for k in active if k not in PERCEPTUAL_METRICS]
    pure_keys = [k for k in base_keys if k not in TORCHMETRICS_METRICS]

    if perceptual:
        try:
            eng = PixelMetricEngine(active, device)
            # MS-SSIM (5 scales, kernel 11) requires H, W > 160; 192x192 exercises every metric.
            probe = torch.zeros(1, 3, 192, 192, device=eng.device)
            eng.score(probe, probe)
            return active, eng
        except Exception as exc:  # noqa: BLE001 - offline box / missing weights or torchmetrics
            if isinstance(exc, ModuleNotFoundError) and (
                (exc.name or "").split(".")[0] == "torchmetrics"
                or "'torchmetrics'" in str(exc)
            ):
                print(
                    f"note: skipping ssim/ms_ssim/lpips/dists ({_install_metrics_hint()}): "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                return pure_keys, PixelMetricEngine(pure_keys, device)
            print(
                f"note: skipping perceptual metrics (lpips/dists): {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    if any(k in TORCHMETRICS_METRICS for k in base_keys):
        try:
            return base_keys, PixelMetricEngine(base_keys, device)
        except Exception as exc:  # noqa: BLE001 - torchmetrics not installed
            print(
                f"note: skipping ssim/ms_ssim ({_install_metrics_hint()}): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return pure_keys, PixelMetricEngine(pure_keys, device)

    return base_keys, PixelMetricEngine(base_keys, device)


def tensor_to_uint8_hwc(pixels: torch.Tensor):
    """Convert `[1, 3, H, W]` or BHWC float tensor in `[0, 1]` to HWC uint8 numpy on GPU first."""
    t = pixels.detach().clamp(0, 1)
    while t.ndim > 4:  # video latents decode to [B, T, H, W, C]; keep middle frame
        t = t[:, t.shape[1] // 2]
    if t.ndim == 4:
        t = t[t.shape[0] // 2]
    if t.ndim == 3 and t.shape[0] in (3, 4) and t.shape[-1] not in (3, 4):
        t = t.permute(1, 2, 0)
    # Scale & cast to uint8 on GPU before PCIe transfer (4x smaller host copy, no CPU float work).
    return t.mul(255.0).round().to(torch.uint8).cpu().numpy()


def save_image_atomic(
    array,
    path: Path,
    *,
    compress_level: int = 4,
    webp_method: int = 4,
) -> None:
    """Write an RGB uint8 HWC array to *path* (PNG or lossless WebP) via temp file + atomic `os.replace`.

    Prevents zero-byte or truncated images from remaining in the cache if the
    process is interrupted (SIGTERM / SIGKILL) mid-compression.
    """
    from PIL import Image

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        im = Image.fromarray(array)
        if dest.suffix.lower() == ".webp":
            im.save(tmp, format="WEBP", lossless=True, method=webp_method)
        else:
            im.save(tmp, format="PNG", compress_level=compress_level)
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


save_png_atomic = save_image_atomic


class AsyncPngWriter:
    """Overlap Pillow PNG/WebP compression across background CPU threads so GPU never stalls."""

    def __init__(self, max_workers: int = 4, compress_level: int = 4, webp_method: int = 4):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._futures: list[Future] = []
        self._compress_level = compress_level
        self._webp_method = webp_method

    @staticmethod
    def _write(array, path: Path, compress_level: int, webp_method: int) -> None:
        save_image_atomic(
            array, path, compress_level=compress_level, webp_method=webp_method
        )

    def submit(self, pixels: torch.Tensor, path: Path) -> None:
        array = tensor_to_uint8_hwc(pixels)
        # Bound queued host arrays so memory stays flat on large runs.
        if len(self._futures) >= 16:
            self._futures.pop(0).result()
        self._futures.append(
            self._pool.submit(
                self._write, array, path, self._compress_level, self._webp_method
            )
        )

    def flush(self) -> None:
        for fut in self._futures:
            fut.result()
        self._futures.clear()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
