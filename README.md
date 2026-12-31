# FashionMNIST-Neural-Net
### 3) FashionMNIST Neural Net — `README.md`

```markdown
# FashionMNIST Classifier (PyTorch)

Train a small fully connected network to classify FashionMNIST clothing images into 10 classes.

## Architecture

- Input: 28×28 grayscale → flatten to 784
- `Linear(784 → 256)` + ReLU
- `Linear(256 → 128)` + ReLU
- `Linear(128 → 10)`
- Loss: `CrossEntropyLoss`
- Optimizer: Adam (`lr=0.001`)
- Batch size: 64 · Epochs: 5

## Stack

- PyTorch, torchvision

## Setup & run

```bash
pip install torch torchvision
python fashion_mnist.py
Data downloads automatically to ./data.

Known fix before demos (Day 83)
Call train mode correctly each epoch:

Python

model.train()  # not model.train
