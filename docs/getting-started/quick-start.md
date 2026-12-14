# Quick Start

This page trains the two-layer network on MNIST. Everything runs on the CPU through PyTorch; nothing here uses the Apple Neural Engine. Install the package first: see [Installation](installation.md).

## Command line

All three of `--dataset`, `--epochs` and `--output` are required. The folder that will hold the output file must already exist, and so must the parent of the dataset folder. The first run downloads MNIST into the dataset folder.

```bash
python -m ane_trainer --dataset ./mnist_data --epochs 5 --output model.pt
python -m ane_trainer --dataset ./mnist_data --epochs 10 --output model.pt --batch-size 64 --learning-rate 0.005
```

The command prints one line per epoch, `Epoch N: Loss x.xxxx`, and saves the weights with `torch.save(model.state_dict(), ...)`. Defaults are batch size 32 and learning rate 0.01 (plain SGD, no momentum).

## Python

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

## Modules

| Module | Main function | What it does |
| :--- | :--- | :--- |
| `ane_trainer.cli` | `main_cli()` | Parses the arguments and runs the training loop. |
| `ane_trainer.data` | `load_dataset()` | Downloads and loads MNIST as NumPy arrays. |
| `ane_trainer.models` | `build_model()` | Builds the two-layer network. |
| `ane_trainer.core` | `train_step()`, `ane_forward_pass()` | One SGD step; a forward pass that runs on the CPU. |
| `ane_trainer.utils` | `is_apple_silicon()` | Reports whether the machine is an Apple Silicon Mac. |

There is no `Trainer` class, no `run_training()` function, no model export and no evaluation helper.
