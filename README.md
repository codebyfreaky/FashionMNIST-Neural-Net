# FashionMNIST Neural Network

A simple fully connected neural network built with **PyTorch** to classify FashionMNIST clothing images into 10 categories.

---

## Model Architecture

- Input: 28×28 grayscale image → flattened to 784 features
- Linear(784 → 256) + ReLU
- Linear(256 → 128) + ReLU
- Linear(128 → 10)
- Loss: CrossEntropyLoss
- Optimizer: Adam (lr=0.001)

---

## Tech Stack

- Python
- PyTorch
- torchvision

---

## How to Run

```bash
pip install torch torchvision
python main.py
```

The FashionMNIST dataset will download automatically.

---

## What I learned

- Building a basic neural network in PyTorch
- Training loop structure
- Using activation functions (ReLU)
- Working with image classification datasets

---

## Future Improvements

- Add validation accuracy tracking
- Try Convolutional Neural Network (CNN)
- Experiment with different architectures and learning rates
