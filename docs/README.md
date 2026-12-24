# Documentation

Install, quick start, and license live in [../README.md](../README.md).

| Guide | Contents |
|---|---|
| [cli.md](cli.md) | All `main.py` subcommands, options, environment variables, exit codes |
| [config.md](config.md) | YAML/JSON schema, rules, per-format options, examples, provenance |
| [calibration.md](calibration.md) | `global` vs `sequential` modes, `calibration:` schema, bundle cache |
| [formats.md](formats.md) | Supported formats, reserved names, ComfyUI loadability |
| [presets.md](presets.md) | Included configs in `configs/` and how to pick one |
| [evaluation.md](evaluation.md) | How to run evaluations and read quality metrics |
| [webui.md](webui.md) | Studio WebUI launch options, workflow, A/B viewer, shortcuts |
| [../spec_docs/README.md](../spec_docs/README.md) | Design decisions, architecture internals, benchmarks, studies |

## Running Tests

```bash
pytest -q
```

Tests require PyTorch and no model checkpoints.
