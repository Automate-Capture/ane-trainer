#!/usr/bin/env python3
# ruff: noqa: E501
"""Figures for the README. Run: python3 figures.py  (writes into the folder above)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def step() -> Fig:
    f = Fig(
        760, 292,
        "One training step on a batch of 32 MNIST digits: the batch goes through the two-layer "
        "SimpleNN, CrossEntropyLoss, a backward pass and an SGD update, all as PyTorch CPU "
        "operations. The Apple Neural Engine is shown dashed because no code calls it.",
    )
    f.tag(24, 22, "One call to train_step() on one batch")
    y, h = 66, 64
    f.group(156, 34, 548, 118, "PyTorch, on the CPU", id="cpu")
    f.box(24, y, 112, h, "x_batch", "32 digits, 784 pixels each", id="x")
    f.box(176, y, 160, h, "SimpleNN", "Linear, ReLU, Linear", kind="accent", id="m")
    f.box(366, y, 140, h, "CrossEntropyLoss", "logits vs. labels", id="l")
    f.box(536, y, 148, h, "backward, SGD", "weights updated", id="u")
    f.link("x", "m")
    f.link("m", "l")
    f.link("l", "u")
    f.box(176, 184, 330, 52, "Apple Neural Engine", "no code calls it", kind="ghost", id="ane")
    f.text(526, 196, "is_apple_silicon() is checked in", "note")
    f.text(526, 212, "ane_forward_pass() only, which then", "note")
    f.text(526, 228, "also runs on the CPU.", "note")
    f.text(24, 274, "Training and inference both run on the CPU, on any machine PyTorch supports.", "say")
    return f


if __name__ == "__main__":
    step().save(OUT / "step")
