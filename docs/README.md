# Documentation

Install, quick start, and license live in [../README.md](../README.md).

| Guide | Contents |
|---|---|
| [presets.md](presets.md) | Included configs, calibration prompts, and evaluation sample presets |
| [formats.md](formats.md) | Supported formats, reserved names, ComfyUI loadability |
| [config.md](config.md) | YAML/JSON schema, rules, per-format options, examples, provenance |
| [calibration.md](calibration.md) | `global` vs `sequential` modes, `calibration:` schema, bundle cache |
| [evaluation.md](evaluation.md) | How to run evaluations and read quality metrics |
| [webui.md](webui.md) | Local WebUI launch options, workflow, A/B viewer, shortcuts |
| [cli.md](cli.md) | All `main.py` subcommands, options, environment variables, exit codes |
| [../spec_docs/README.md](../spec_docs/README.md) | Design decisions, architecture internals, benchmarks, studies |

## Running Tests

```bash
pytest -q -m "not gpu"   # CPU unit tests
pytest -q                # includes CUDA / comfy_kitchen tests
```

No model checkpoints are needed.
