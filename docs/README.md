# Documentation

Install, quick start and the tool list live in the project README:
[../README.md](../README.md).

| file | contents |
|---|---|
| [cli.md](cli.md) | every option, exit codes, examples |
| [config.md](config.md) | YAML schema, rules, per-format options, selection order, examples, provenance |
| [calibration.md](calibration.md) | `global` vs `sequential` modes, full `calibration:` sub-block schema, bundles, costs |
| [evaluation.md](evaluation.md) | how to read latent, pixel, tail, paired win-rate and build-time metrics |
| [formats.md](formats.md) | the ten policies, the three reserved names, and what ComfyUI loads |
| [presets.md](presets.md) | the configs that ship, and how to pick one |
| `spec_docs/` | why it is built this way, with the measurements behind each choice |
| `spec_docs/benchmarks/configs/` | the configs that produced those measurements |

## Tests

```bash
pytest -q
```

The suite needs torch; `test_catalog.py` additionally spawns an interpreter to
prove that importing the CLI does not.
