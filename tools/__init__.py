"""Repository tools, importable as `tools.<name>`.

This file exists to make the directory a regular package: a namespace package
loses to any regular package named `tools` earlier on sys.path (the Hermes
runtime ships one), so `from tools.sampling import ...` would resolve to the
wrong tree.
"""
