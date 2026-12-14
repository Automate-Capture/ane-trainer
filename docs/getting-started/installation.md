# Installation

The package is not published on PyPI. Install it from source:

```bash
git clone https://github.com/Automate-Capture/ane-trainer.git
cd ane-trainer
pip install .
```

For development (tests and the linter), use `pip install -e ".[dev]"` instead. The repository is `ane-trainer`; the Python package is `ane_trainer`.

## Requirements

- Python 3.10 or later.
- NumPy, PyTorch and torchvision, installed by `pip`.
- Any operating system PyTorch supports. Training runs on the CPU everywhere; nothing uses the Neural Engine.
- The first run downloads MNIST into the folder you name, so the machine needs network access then.
