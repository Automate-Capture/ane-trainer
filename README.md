# ANE Trainer

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10 or later">
  <a href="https://automate-capture.github.io/ane-trainer/"><img src="https://img.shields.io/badge/docs-site-blue.svg" alt="Documentation"></a>
</p>

ANE Trainer trains a small two-layer network on MNIST handwritten digits with PyTorch, and wraps the forward pass in a function meant to be routed to the Apple Neural Engine later.

**Status:** an experimental implementation, installed from source. **No part of it runs on the Neural Engine yet**: all training and inference run on the CPU through PyTorch, on any operating system. It has no recorded training results; the repository's own paper (`paper/`) says empirical results on ANE training are not available.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/step-dark.svg">
    <img src="docs/assets/figures/step-light.svg" alt="One training step on a batch of 32 MNIST digits: the batch goes through the two-layer SimpleNN, CrossEntropyLoss, a backward pass and an SGD update, all as PyTorch CPU operations. The Apple Neural Engine is shown dashed because no code calls it." width="792">
  </picture>
</p>

The Apple Neural Engine (ANE) is the accelerator in Apple Silicon chips. Apple exposes it for running trained models, not for training. The project asks whether training could be made to use it through undocumented interfaces. The code so far is the surrounding scaffold: data loading, a model, a training step and a command line. In `ane_trainer/core.py`, `ane_forward_pass()` calls `is_apple_silicon()` and then runs the model on the CPU in every case; the branch where the ANE would be used is an empty placeholder. `train_step()` does not call `ane_forward_pass()` at all.

## Try it

```bash
git clone https://github.com/Automate-Capture/ane-trainer.git
cd ane-trainer
pip install .
```

The repository is `ane-trainer`; the Python package is `ane_trainer`. It needs Python 3.10 or later and installs NumPy, PyTorch and torchvision. The first run downloads MNIST into the folder you name, so the folder's parent must exist.

Train from the command line (all three of `--dataset`, `--epochs` and `--output` are required; the output folder must exist):

```bash
python -m ane_trainer --dataset ./mnist_data --epochs 5 --output model.pt
python -m ane_trainer --dataset ./mnist_data --epochs 10 --output model.pt --batch-size 64 --learning-rate 0.005
```

It prints one line per epoch, `Epoch N: Loss x.xxxx`, and saves the weights with `torch.save(model.state_dict(), ...)`.

Or call the pieces from Python:

```python
import numpy as np
import torch
from ane_trainer.models import build_model
from ane_trainer.data import load_dataset
from ane_trainer.core import train_step, ane_forward_pass

X_train, y_train, X_test, y_test = load_dataset("./mnist_data")  # X: (N, 28, 28) float32 in [0, 1]

model = build_model(input_size=784, hidden_size=128, output_size=10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = torch.nn.CrossEntropyLoss()

x_batch = X_train[:32].reshape(32, 784).astype(np.float32)
y_batch = y_train[:32]
loss = train_step(model, x_batch, y_batch, optimizer, loss_fn)
print(f"Loss: {loss:.4f}")

logits = ane_forward_pass(model, x_batch)  # numpy float32, shape (32, 10); CPU in every case today
```

`example.py` in the repository root runs a 3-epoch version of the same workflow.

## What is and is not measured

Nothing about speed, accuracy or energy use is recorded in the repository. The tests in `tests/` check input validation, platform detection and the basic functions; whether they pass on your machine is for you to run (`pip install pytest`, then `pytest tests/`). Nothing was tried on a Mac with an Apple chip, and no Neural Engine code path exists to try.

## How the code is organised

`ane_trainer/__main__.py` calls `ane_trainer/cli.py`, which loads data with `data.py`, builds the model with `models.py` and loops over `train_step()` in `core.py`. `utils.py` holds the Apple Silicon check.

```mermaid
graph TD
    A[CLI: ane_trainer/cli.py] --> B(Core Logic: ane_trainer/core.py);
    B --> C{Data Handling: ane_trainer/data.py};
    B --> D{Model Definition: ane_trainer/models.py};
    B --> E[Utils: ane_trainer/utils.py];
    E -->|is_apple_silicon| F[CPU Fallback -- ANE placeholder];
```

## API Reference

### `ane_trainer.data.load_dataset(dataset_path: str) -> Tuple[ndarray, ndarray, ndarray, ndarray]`
Downloads (if needed) and loads MNIST from the given filesystem path.

*Args:* `dataset_path` -- directory where MNIST data is stored/cached (created if missing).

*Returns:* `(X_train, y_train, X_test, y_test)` -- numpy arrays. Images are float32 normalized to [0, 1], labels are int64 in [0, 9].

### `ane_trainer.models.build_model(input_size: int, hidden_size: int, output_size: int) -> torch.nn.Module`
Constructs a 2-layer feedforward network (Linear -> ReLU -> Linear). All three arguments are required.

*Returns:* A `SimpleNN` instance (subclass of `torch.nn.Module`).

### `ane_trainer.core.train_step(model, x, y, optimizer, loss_fn) -> float`
Performs one training iteration: forward pass, loss, backward pass, optimizer step.

*Args:* `model` (Module), `x` (ndarray float32, shape `(batch, 784)`), `y` (ndarray int64, shape `(batch,)`), `optimizer` (Optimizer), `loss_fn` (Module).

*Returns:* Scalar loss value as `float`.

### `ane_trainer.core.ane_forward_pass(model, x) -> ndarray`
Runs inference with Apple Silicon detection. Currently falls back to CPU in all cases (ANE path is a placeholder).

*Args:* `model` (Module in eval mode), `x` (ndarray float32, shape `(batch, 784)`).

*Returns:* Output logits as ndarray float32, shape `(batch, 10)`.

### `ane_trainer.utils.is_apple_silicon() -> bool`
Returns `True` if running on Darwin with an ARM64 processor.

## Background

The repository's own write-up is `paper/ANE-Trainer-Young2026.pdf` (source `paper/main.tex`), with a longer discussion in the [research page](https://automate-capture.github.io/ane-trainer/research/). It describes the goal and calls the code a proof-of-concept skeleton. The repository does not name any other paper that it implements.

This is one of the organisation's experimental implementations. Published code alone does not establish independent reproduction or production readiness.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
