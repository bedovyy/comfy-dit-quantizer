from __future__ import annotations

import json
import sys

from safetensors import safe_open

TARGET_KEYWORDS = (
    "input_scale",
    "scale_input",
    "weight_scale_2",
    "weight_scale",
    "scale_weight",
    "comfy_quant",
)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: check_safetensors.py FILE.safetensors", file=sys.stderr)
        return 2
    with safe_open(args[0], framework="pt") as f:
        metadata = f.metadata()
        print("=== Metadata ===")
        if metadata:
            for key, value in metadata.items():
                print(f"{key}: {value}")
        else:
            print("no metadata.")

        print("=== layers ===")
        for key in f.keys():
            tensor_slice = f.get_slice(key)
            shape = tensor_slice.get_shape()
            dtype = tensor_slice.get_dtype()
            print(f"[{key:<40}] {str(shape):<20} {dtype}", end=" ")
            if any(word in key for word in TARGET_KEYWORDS) and (not shape or shape == [1]):
                tensor = f.get_tensor(key)
                if tensor.numel() == 1:
                    print(f"{tensor.item():.12f}")
                else:
                    print()
            elif len(shape) == 1 and "comfy_quant" in key:
                tensor = f.get_tensor(key)
                print(json.loads(bytes(tensor.detach().cpu().view(-1).tolist()).decode("utf-8")))
            else:
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
