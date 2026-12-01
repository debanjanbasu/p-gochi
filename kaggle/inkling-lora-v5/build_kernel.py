#!/usr/bin/env python3
"""Build the single-file Kaggle LoRA-training kernel.

Kaggle script kernels upload only ``code_file``, so train_lora.py and
kernel_driver.py are inlined into kernel.py (same pattern as
inkling-eval/build_kernel.py).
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
    trainer = strip_future_import(read("train_lora.py"))
    loader = strip_future_import(read("../inkling-lora/v4_artifact.py"))
    driver = strip_future_import(read("kernel_driver.py"))

    shim = '''
import sys as _sys, types as _types
# Register the inlined modules under their real names so `import v4_artifact`
# and `import train_lora` inside the driver resolve to this file.
_sys.modules.setdefault("train_lora", _sys.modules[__name__])
_sys.modules.setdefault("v4_artifact", _sys.modules[__name__])
'''
    # Put the trainer definition FIRST (so `import train_lora` in the driver
    # resolves to this module), then the driver's main() guarded.
    # Rename the trainer's main so the driver's main() is the entry point.
    trainer = trainer.replace("def main() -> None:", "def train_main() -> None:", 1)
    trainer = trainer.replace('if __name__ == "__main__":\n    main()', '')
    body = "\n".join([
        '"""Kaggle kernel: train a system-1 LoRA adapter on the compressed\n'
        'Inkling-2-Mini (v4) model.  See kaggle/inkling-lora/ in the repo.\n"""',
        shim,
        "# ---- inlined v4_artifact.py ----",
        loader,
        "# ---- inlined train_lora.py (entry renamed to train_main) ----",
        trainer,
        "# ---- inlined kernel_driver.py ----",
        driver,
    ])
    OUT.write_text(body)
    print(f"wrote {OUT} ({len(body)} bytes)")


if __name__ == "__main__":
    main()
