# ANE Trainer

ANE Trainer trains a small two-layer network on MNIST handwritten digits with PyTorch, and wraps the forward pass in a function meant to be routed to the Apple Neural Engine later.

!!! warning "Status"
    This is an experimental implementation, installed from source. **No part of it runs on the Neural Engine yet.** All training and inference run on the CPU through PyTorch, on any operating system. The repository has no recorded training results, and it is not published on PyPI.

![One training step on a batch of 32 MNIST digits: the batch goes through the two-layer SimpleNN, CrossEntropyLoss, a backward pass and an SGD update, all as PyTorch CPU operations. The Apple Neural Engine is shown dashed because no code calls it.](assets/figures/step-light.svg#only-light)
![One training step on a batch of 32 MNIST digits: the batch goes through the two-layer SimpleNN, CrossEntropyLoss, a backward pass and an SGD update, all as PyTorch CPU operations. The Apple Neural Engine is shown dashed because no code calls it.](assets/figures/step-dark.svg#only-dark)

## What it is

The Apple Neural Engine (ANE) is the accelerator in Apple Silicon chips. Apple exposes it for running trained models, not for training. The project asks whether training could be made to use it through undocumented interfaces. The code so far is the surrounding scaffold:

- `ane_trainer.data.load_dataset()` downloads and loads MNIST.
- `ane_trainer.models.build_model()` builds a two-layer network (Linear, ReLU, Linear).
- `ane_trainer.core.train_step()` runs one SGD step on the CPU.
- `ane_trainer.core.ane_forward_pass()` checks for Apple Silicon and then runs the model on the CPU in every case. The branch where the ANE would be used is an empty placeholder.
- `python -m ane_trainer` loops over `train_step()` and saves the weights.

## Next steps

- [Installation](getting-started/installation.md) and [Quick Start](getting-started/quick-start.md) show how to install from source and run a training.
- [Architecture](architecture.md) describes how the modules fit together.
- [API Reference](reference.md) lists the functions that exist.
- [Research](research.md) gives the background and the open questions.
