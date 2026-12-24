"""Single connection boundary between the WebUI and the ditquant/tools CLIs.

Thin re-export facade over `webui/services/{env,config_cli,runs,inspect}.py` so
existing callers (`webui/server.py`, `webui/jobs.py`, `tests/test_webui.py`) keep
importing from `bridge` unchanged.
"""
from __future__ import annotations

from pathlib import Path
import sys

_WEBUI_DIR = Path(__file__).resolve().parent
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))

from services.env import (  # noqa: E402, F401
    MODEL_DIRS_DEFAULT,
    CLIP_DIRS_DEFAULT,
    VAE_DIRS_DEFAULT,
    CONFIG_EXTS,
    _FALLBACK_CAL_DEFAULTS,
    _FALLBACK_AWQ_DEFAULTS,
    BridgeConfig,
    effective_save_dir,
    effective_hessians_dir,
    effective_compare_cache_dir,
    resolve_save_dir,
    validate_comfyui_checkout,
    resolve_comfyui_arg,
    resolve_models_dir,
    detect_gpu,
    catalog_names,
    _read_config_literals,
    _CLIP_TYPES_FALLBACK,
    _MODEL_CLIP_VAE_GUIDE,
    discover_comfyui_clip_info,
    read_model_hints,
    get_schema,
    slug,
    resolve_under,
    iter_matching,
    resolve_config,
    resolve_sample_spec,
    resolve_prompt_file,
    _config_folders,
    comfyui_index,
    clear_path_cache,
    model_roots,
    resolve_model_path,
    list_configs,
    list_samples,
    list_prompts,
    count_prompts,
    list_model_items,
)
from services.config_cli import (  # noqa: E402, F401
    _parse_yaml_or_json,
    dump_config_text,
    inspect_config_text,
    build_flag_args,
    normalize_dst,
    check_dst_status,
    _config_calibration_hint,
    _effective_quantize_flags,
    _assemble_quantize_argv,
    preview_quantize_argv,
    build_quantize_argv,
    build_validate_argv,
    extract_validate_json,
    _compare_option_args,
    _assemble_compare_argv,
    preview_compare_argv,
    build_compare_argv,
    normalize_progress,
    subprocess_env,
)
from services.runs import (  # noqa: E402, F401
    _compare_cache_mod,
    _find_compare_json,
    _AUTO_RUN_RE,
    _short_cand_label,
    list_compare_runs,
    load_compare_result,
    resolve_compare_image,
    preview_delete_compare_runs,
    delete_compare_runs,
    list_compare_cache,
    delete_compare_cache,
)
from services.inspect import (  # noqa: E402, F401
    _read_safetensors_header_cached,
    _read_safetensors_header,
    inspect_model_layers,
    _read_hessian_manifest,
    _prompt_hash16,
    _load_prompt_lines,
    _known_prompt_presets_by_hashes,
    _identify_prompt_preset,
    _hessian_settings_parts,
    _settings_key_from_manifest,
    _covered_hashes_from_manifest,
    check_hessian_cache,
    list_hessian_bundles,
    delete_hessian_bundles,
)
