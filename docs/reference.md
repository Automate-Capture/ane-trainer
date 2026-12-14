# ANE Trainer API Reference

`ane_trainer` trains a two-layer network on MNIST with PyTorch. Everything runs on the CPU; no function in the package uses the Apple Neural Engine. `ane_forward_pass()` checks for Apple Silicon and then falls back to the CPU in every case.

## Package structure

| Module | Purpose |
| :--- | :--- |
| `ane_trainer/__init__.py` | Exposes `__version__` only. |
| `ane_trainer/__version__.py` | Holds the version string. |
| `ane_trainer/__main__.py` | Entry point for `python -m ane_trainer`. |
| `ane_trainer/cli.py` | Command-line interface (`argparse`) and the epoch loop. |
| `ane_trainer/core.py` | `train_step()` and `ane_forward_pass()`. |
| `ane_trainer/data.py` | `load_dataset()`. |
| `ane_trainer/models.py` | `SimpleNN` and `build_model()`. |
| `ane_trainer/utils.py` | `is_apple_silicon()`. |
| `example.py` | A 3-epoch example script in the repository root. |
| `tests/` | Tests for validation, platform detection and the basic functions. |

## Command line

```bash
python -m ane_trainer --dataset ./mnist_data --epochs 5 --output model.pt
```

| Flag | Required | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--dataset PATH` | yes | | Folder for MNIST (created if missing; its parent must exist). |
| `--epochs N` | yes | | Number of epochs. |
| `--output PATH` | yes | | File for the saved weights; its folder must exist. |
| `--batch-size N` | no | 32 | Batch size. |
| `--learning-rate LR` | no | 0.01 | SGD learning rate. |

It prints `Epoch N: Loss x.xxxx` once per epoch and exits with 0, or with 1 on a dataset, training or save error.

## `ane_trainer.data.load_dataset(dataset_path: str) -> Tuple[ndarray, ndarray, ndarray, ndarray]`

Downloads (if needed) and loads MNIST from the given folder.

Returns `(X_train, y_train, X_test, y_test)`. Images are float32 arrays of shape `(N, 28, 28)` in [0, 1]; labels are int64 in [0, 9]. Raises `OSError` if the parent of `dataset_path` does not exist and `RuntimeError` if the download fails.

## `ane_trainer.models.build_model(input_size: int, hidden_size: int, output_size: int) -> torch.nn.Module`

Builds a `SimpleNN`: `Linear(input_size, hidden_size)`, ReLU, `Linear(hidden_size, output_size)`. All three arguments are required. It returns logits; there is no softmax.

```python
from ane_trainer.models import build_model

model = build_model(input_size=784, hidden_size=128, output_size=10)
```

## `ane_trainer.core.train_step(model, x, y, optimizer, loss_fn) -> float`

One training iteration on the CPU: forward pass, loss, backward pass, optimiser step. `x` is a float32 array of shape `(batch, 784)`, `y` an int64 array of shape `(batch,)` with values in [0, 9]. Returns the loss as a `float`. Raises `ValueError` for a shape, dtype or label-range mismatch.

## `ane_trainer.core.ane_forward_pass(model, x) -> ndarray`

Puts the model in eval mode, calls `is_apple_silicon()`, and returns the output logits as a float32 array of shape `(batch, 10)`. The Apple Silicon branch is an empty placeholder, so the result is computed on the CPU in every case. `train_step()` does not call this function.

## `ane_trainer.utils.is_apple_silicon() -> bool`

Returns `True` when `platform.system()` is `Darwin` and `platform.processor()` contains "arm"; otherwise `False`. It was not run on a Mac for this documentation.

## Example script

`example.py` loads MNIST, trains for 3 epochs with batch size 32 and learning rate 0.01, and saves the weights to `./trained_model.pt`. Run it from the repository root with `python example.py`.
