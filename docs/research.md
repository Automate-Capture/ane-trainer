# Research Background: Training Neural Networks on the Apple Neural Engine

## 1. Introduction and problem statement

The Apple Neural Engine (ANE) is the accelerator in Apple Silicon chips. Apple exposes it for running trained models, mainly through Core ML. It does not offer an official, high-level way to train a network on it. PyTorch and TensorFlow train on CPUs and GPUs.

The question behind this project is whether a small network (a small multilayer perceptron on MNIST) could be trained with the ANE doing the forward and backward passes, by using undocumented interfaces. The `ane_trainer` package was started to explore that.

**Status.** The question is open. The package does not call the Neural Engine and does not reverse-engineer any interface. It trains a two-layer network on MNIST with PyTorch on the CPU. `ane_forward_pass()` checks for Apple Silicon and then computes on the CPU in every case, and the training step does not call it. No result about accuracy, speed or energy is recorded in the repository, and nothing was run on a Mac with an Apple chip.

## 2. Related approaches

- **Standard training.** Training normally runs on GPUs or TPUs through frameworks such as PyTorch and TensorFlow.
- **On-device inference.** Core ML takes a model trained elsewhere and runs it on the ANE. It does not train on the device.
- **Custom kernels.** Researchers sometimes write kernels for one accelerator. Such work is tied to the platform and the hardware.

No claim is made here that nothing similar exists; no literature search was done for this project.

## 3. What the project contains

- A data loader for MNIST, a two-layer network, a CPU training step and a command line (`python -m ane_trainer`).
- A forward-pass function with an Apple Silicon check and an empty placeholder where an ANE call would go.

What it would need to count as ANE training, none of which exists yet: a way to run the forward pass on the ANE, a way to obtain gradients from it, a weight update path, and a measurement that compares it with CPU training.

## 4. Limitations and future work

- Undocumented interfaces can change with any OS or hardware update, and have no official support.
- Backpropagation through such an interface is unsolved here.
- It is unknown whether the ANE would be faster or more energy-efficient than the CPU or GPU for this task. That has not been measured.

Future work, in order: write the ANE forward pass for one layer and compare its output with PyTorch; find a way to get gradients; then measure speed and energy against CPU training.

## 5. References

- Apple Developer Documentation, *Core ML*. The ANE is used for inference through Core ML.
