# ANE Trainer Architecture

## Overview

`ane_trainer` is a small Python package that trains a two-layer network on MNIST with PyTorch. It also contains `ane_forward_pass()`, a function meant to route the forward pass to the Apple Neural Engine (ANE) later. That routing does not exist: the function checks for Apple Silicon and then runs the model on the CPU in every case, and `train_step()` does not call it. No part of the package talks to the Neural Engine.

## Module relationships

```mermaid
graph TD
    M[__main__.py] --> A[cli.py]
    A --> C[data.py: load_dataset]
    A --> D[models.py: build_model]
    A --> B[core.py: train_step]
    B --> P[PyTorch on the CPU]
    B -.->|ane_forward_pass, not called by train_step| E[utils.py: is_apple_silicon]
    E -.-> F[CPU fallback; ANE branch is an empty placeholder]
```

## Modules

| Module | Role |
| :--- | :--- |
| `ane_trainer/__init__.py` | Exposes `__version__` only. |
| `ane_trainer/__version__.py` | Holds the version string. |
| `ane_trainer/__main__.py` | Entry point for `python -m ane_trainer`; calls `cli.main_cli()`. |
| `ane_trainer/cli.py` | Parses `--dataset`, `--epochs`, `--output`, `--batch-size` and `--learning-rate`, then runs the epoch loop and saves the weights. |
| `ane_trainer/core.py` | `train_step()` (one SGD step on the CPU) and `ane_forward_pass()` (CPU forward pass after an Apple Silicon check). |
| `ane_trainer/data.py` | `load_dataset()`: downloads MNIST through torchvision and returns float32 images in [0, 1] and int64 labels. |
| `ane_trainer/models.py` | `SimpleNN` (Linear, ReLU, Linear) and `build_model()`. |
| `ane_trainer/utils.py` | `is_apple_silicon()`: true on Darwin when the processor string contains "arm". |
| `example.py` | A 3-epoch script of the same workflow. |

## Data flow

1. `python -m ane_trainer` calls `cli.main_cli()`, which parses the arguments.
2. `load_dataset()` loads MNIST. The command line then flattens each image from 28 by 28 to 784 values.
3. `build_model(784, 128, 10)` builds the network. An SGD optimiser and `CrossEntropyLoss` are created.
4. For every batch, `train_step()` runs the forward pass, the loss, the backward pass and the optimiser step as ordinary PyTorch CPU operations, and returns the loss.
5. After each epoch the command prints `Epoch N: Loss x.xxxx`. At the end it saves the weights with `torch.save`.

The test accuracy is never computed: the test set is loaded but not used.
