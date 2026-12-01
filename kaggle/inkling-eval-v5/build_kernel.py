#!/usr/bin/env python3
"""Build the single-file Kaggle v5-eval kernel (v4_artifact.py + driver).

The v5 artifact stores one integer code per BYTE (group 128) instead of
bit-packing the row (group 64).  `v4_artifact.py` reads the layout from the
artifact's `<bank>.expert_meta` tensor, so the same loader handles both.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "kernel.py"


def read(name: str) -> str:
    return (HERE / name).read_text()


def strip_future_import(src: str) -> str:
    return re.sub(r"^from __future__ import .*\n", "", src, flags=re.M)


def main() -> None:
    loader = strip_future_import(read("../inkling-lora/v4_artifact.py"))
    driver = strip_future_import(read("eval_driver_v5.py"))

    shim = '''
import sys as _sys
# `import v4_artifact` inside the driver resolves to this file.
_sys.modules.setdefault("v4_artifact", _sys.modules[__name__])
'''
    body = "\n".join([
        '"""Kaggle kernel: evaluate the published v5 hybrid Inkling-2-Mini\n'
        'artifact (byte-per-code expert layout).\n'
        'See kaggle/inkling-eval-v5/ in the repo.\n"""',
        shim,
        "# ---- inlined v4_artifact.py ----",
        loader,
        "# ---- inlined eval_driver_v5.py ----",
        driver,
    ])
    OUT.write_text(body)
    print(f"wrote {OUT} ({len(body)} bytes)")


if __name__ == "__main__":
    main()
