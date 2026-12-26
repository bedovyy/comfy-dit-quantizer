"""Zero-torch WebUI bridge helpers for checkpoint modifiability inspection & patching."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config_cli import normalize_dst
from .env import (
    BridgeConfig,
    effective_hessians_dir,
    effective_save_dir,
    resolve_model_path,
    resolve_under,
)


def _ensure_repo_on_path(cfg: BridgeConfig) -> None:
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _resolve_bundle_path(cfg: BridgeConfig, raw_val: str | None) -> tuple[Path | None, str | None]:
    val = str(raw_val or "").strip()
    if not val:
        return None, None
    hdir = effective_hessians_dir(cfg)
    p = resolve_under(hdir, val)
    if p is not None and p.is_file():
        return p, None
    # Also accept an absolute path already contained under hessians_dir.
    cand = Path(val).expanduser()
    if cand.is_absolute():
        resolved = resolve_under(hdir, cand)
        if resolved is not None and resolved.is_file():
            return resolved, None
    return None, f"calibration bundle not found under {hdir}: {val}"


def _resolve_patch_inputs(
    cfg: BridgeConfig, payload: dict[str, Any]
) -> tuple[Path | None, Path | None, Path | None, str | None]:
    src_raw = str(payload.get("src") or "").strip()
    if not src_raw:
        return None, None, None, "select a source safetensors checkpoint"
    src_p = resolve_model_path(cfg, src_raw)
    if src_p is None or not src_p.is_file():
        return None, None, None, f"source checkpoint not found: {src_raw}"

    donor_p: Path | None = None
    donor_raw = str(payload.get("donor") or "").strip()
    if donor_raw:
        donor_p = resolve_model_path(cfg, donor_raw)
        if donor_p is None or not donor_p.is_file():
            return None, None, None, f"donor checkpoint not found: {donor_raw}"

    bundle_p, berr = _resolve_bundle_path(cfg, payload.get("bundle"))
    if berr:
        return None, None, None, berr

    return src_p, donor_p, bundle_p, None


def _sanitize_ops(cfg: BridgeConfig, raw_ops: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not isinstance(raw_ops, list):
        return None, "ops must be a list"
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_ops):
        if not isinstance(item, dict):
            return None, f"ops[{idx}] must be an object"
        op = dict(item)
        # Never allow arbitrary uncontained per-op donor/bundle paths from the browser.
        if op.get("donor"):
            dp = resolve_model_path(cfg, str(op["donor"]))
            if dp is None or not dp.is_file():
                return None, f"ops[{idx}]: donor checkpoint not found: {op['donor']}"
            op["donor"] = str(dp)
        else:
            op.pop("donor", None)
        if op.get("bundle"):
            bp, berr = _resolve_bundle_path(cfg, str(op["bundle"]))
            if berr or bp is None:
                return None, f"ops[{idx}]: {berr or 'invalid bundle'}"
            op["bundle"] = str(bp)
        else:
            op.pop("bundle", None)
        cleaned.append(op)
    return cleaned, None


def inspect_patch_checkpoint(cfg: BridgeConfig, payload: dict[str, Any]) -> dict[str, Any]:
    """Inspect a safetensors checkpoint for zero-requantization modifiability (zero torch)."""
    src_p, donor_p, bundle_p, err = _resolve_patch_inputs(cfg, payload)
    if err or src_p is None:
        return {"ok": False, "error": err or "invalid source checkpoint"}
    _ensure_repo_on_path(cfg)
    from tools import patch_checkpoint

    try:
        return patch_checkpoint.inspect_patchable(
            src_p, donor_path=donor_p, bundle_path=bundle_p
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def preview_patch_argv(cfg: BridgeConfig, payload: dict[str, Any]) -> list[str]:
    """Human-readable `main.py patch` CLI preview matching the active form state."""
    src_raw = str(payload.get("src") or "").strip()
    src_p = resolve_model_path(cfg, src_raw) if src_raw else None
    src_tok = str(src_p) if src_p is not None else (src_raw or "<src.safetensors>")

    dst_raw = normalize_dst(str(payload.get("dst") or ""))
    if dst_raw:
        base = effective_save_dir(cfg)
        dst_p = resolve_under(base, dst_raw)
        dst_tok = str(dst_p) if dst_p is not None else dst_raw
    else:
        dst_tok = "<dst.safetensors>"

    argv = [sys.executable, str(cfg.repo_root / "main.py"), "patch", src_tok, dst_tok]
    donor_raw = str(payload.get("donor") or "").strip()
    if donor_raw:
        dp = resolve_model_path(cfg, donor_raw)
        argv += ["--replace-from", str(dp) if dp is not None else donor_raw]
    bundle_raw = str(payload.get("bundle") or "").strip()
    if bundle_raw:
        bp, _ = _resolve_bundle_path(cfg, bundle_raw)
        argv += ["--bundle", str(bp) if bp is not None else bundle_raw]
    argv += ["--spec", "<patch-spec.json>"]
    if payload.get("force"):
        argv.append("--force")
    return argv


def preview_patch_plan(cfg: BridgeConfig, payload: dict[str, Any]) -> dict[str, Any]:
    """Dry-run patch operations and return per-layer diffs, blocked reasons, and CLI preview."""
    src_p, donor_p, bundle_p, err = _resolve_patch_inputs(cfg, payload)
    if err or src_p is None:
        return {"ok": False, "error": err or "invalid source checkpoint"}
    ops, oerr = _sanitize_ops(cfg, payload.get("ops") or [])
    if oerr or ops is None:
        return {"ok": False, "error": oerr or "invalid ops"}
    _ensure_repo_on_path(cfg)
    from ditquant.timing import default_history_path
    from tools import patch_checkpoint

    hpath = default_history_path(cfg.work_dir)
    try:
        plan = patch_checkpoint.plan_patch(
            src_p, ops, donor_path=donor_p, bundle_path=bundle_p, history_path=hpath
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    plan["argv"] = preview_patch_argv(cfg, payload)
    return plan


def build_patch_argv(
    cfg: BridgeConfig,
    payload: dict[str, Any],
    *,
    spec_path: Path,
) -> tuple[list[str] | None, Path | None, str | None, dict[str, Any] | None]:
    """Validate inputs, write the temp spec JSON, and build the exact CLI argv list."""
    src_p, donor_p, bundle_p, err = _resolve_patch_inputs(cfg, payload)
    if err or src_p is None:
        return None, None, None, {"error": err or "invalid source checkpoint"}

    ops, oerr = _sanitize_ops(cfg, payload.get("ops") or [])
    if oerr or ops is None:
        return None, None, None, {"error": oerr or "invalid ops"}
    if not ops:
        return None, None, None, {"error": "add at least one patch operation before applying"}

    dst_norm = normalize_dst(str(payload.get("dst") or ""))
    if not dst_norm:
        return None, None, None, {"error": "specify an output checkpoint path"}

    base = effective_save_dir(cfg)
    dst_p = resolve_under(base, dst_norm)
    if dst_p is None and base != cfg.models_dir.resolve():
        dst_p = resolve_under(cfg.models_dir, dst_norm)
    if dst_p is None:
        return None, None, None, {"error": f"invalid output path (must stay under {base})"}

    if dst_p.resolve() == src_p.resolve() and not payload.get("force"):
        return None, None, None, {"error": "output path matches source checkpoint (choose a new output name or confirm overwrite)"}

    spec_obj: dict[str, Any] = {"ops": ops}
    if donor_p is not None:
        spec_obj["donor"] = str(donor_p)
    if bundle_p is not None:
        spec_obj["bundle"] = str(bundle_p)
    spec_path.write_text(json.dumps(spec_obj, indent=2), encoding="utf-8")

    argv = [
        sys.executable,
        str(cfg.repo_root / "main.py"),
        "patch",
        str(src_p),
        str(dst_p),
        "--spec",
        str(spec_path),
        "--json-progress",
    ]
    if payload.get("force"):
        argv.append("--force")
    return argv, dst_p, dst_norm, None
