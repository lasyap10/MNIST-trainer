# MNIST CNN + Siamese Network

A PyTorch project built in two stages: first a CNN that classifies handwritten digits, then a Siamese neural network (SNN) that learns whether two digit images show the same number.

## Siamese network

Instead of predicting which digit an image is, the SNN takes two images and outputs the distance between them. Both images go through the same CNN (shared weights), each comes out as a 10-value embedding (softmax), and the model returns the Euclidean distance between the two embeddings. Small distance means same digit, large distance means different digits.

**How it works**

- **Paired dataset:** `SiameseMNIST` inherits from torchvision's MNIST and overrides `__getitem__` to return `(image1, image2, diff)`, where `diff = 0` for the same digit and `1` for different digits. Pairs are balanced about 50/50, using a lookup of image indices grouped by digit.
- **Contrastive loss** (Hadsell, Chopra & LeCun, 2006):

  ```
  L = (1 - diff) * D^2 + diff * max(0, m - D)^2
  ```

  Same pairs get pulled together. Different pairs get pushed apart until they're at least a margin `m = 1.0` away.
- **Classification:** a pair is predicted "different" if its distance is above a threshold of 0.5.

**Results** (5 epochs, Adadelta, lr = 1, StepLR gamma = 0.7)

| | Accuracy | Avg loss |
|---|---|---|
| Train | 95.25% | 0.042 |
| Test | 95.58% | 0.035 |

## Project structure

| File | What it does |
|---|---|
| `dataset.py` | MNIST transforms (ToTensor + Normalize) and the `SiameseMNIST` paired dataset |
| `dataloader.py` | DataLoaders for the original CNN and for the Siamese network |
| `cnn.py` | `Net` (digit classifier) and `SiameseNeuralNetwork` |
| `train.py` | Trains and tests the original CNN, saves `mnist_cnn.pt` |
| `train_siamese.py` | Trains and tests the SNN with contrastive loss, saves `mnist_siamese.pt` |
| `app.py` | Runs the trained CNN |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python train.py           # original CNN
python train_siamese.py   # Siamese network
```

MNIST downloads automatically into `data/` on the first run.

## References

-
