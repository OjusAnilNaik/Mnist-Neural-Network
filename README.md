# Mnist-Neural-Network

# MNIST Handwritten Digit Classification Using CNN

A handwritten digit recognition project built using **PyTorch** and **Convolutional Neural Networks (CNNs)**. The model is trained on the MNIST dataset to classify grayscale images of handwritten digits into one of ten classes (0–9).

The goal of this project is to understand how convolutional neural networks work, implement a CNN architecture from scratch using PyTorch, and build a complete deep learning workflow involving data loading, model construction, training, evaluation, and visualization.

---

## Project Overview

The **MNIST dataset** contains 70,000 grayscale images of handwritten digits:

- 60,000 training images
- 10,000 testing images
- Image dimensions: 28 × 28 pixels
- Number of classes: 10 (digits 0–9)
- Image channels: 1 (grayscale)

Each image is passed through a CNN, which learns visual patterns such as edges, curves, and digit shapes. The learned features are then passed through fully connected layers to predict the corresponding digit.

## Model Architecture

This project uses a custom CNN consisting of:

- 5 convolutional layers
- 5 ReLU activation functions following the convolutional layers
- 3 max-pooling layers
- 4 fully connected hidden layers
- 1 output layer containing 10 neurons

### Architecture Details

| Layer             | Configuration                | Output Shape |
| ----------------- | ---------------------------- | ------------ |
| Input             | Grayscale image              | 1 × 28 × 28  |
| Conv1             | 32 filters, 3 × 3, padding 1 | 32 × 28 × 28 |
| ReLU + MaxPool    | 2 × 2 pooling                | 32 × 14 × 14 |
| Conv2             | 32 filters, 3 × 3, padding 1 | 32 × 14 × 14 |
| ReLU + MaxPool    | 2 × 2 pooling                | 32 × 7 × 7   |
| Conv3             | 32 filters, 3 × 3, padding 1 | 32 × 7 × 7   |
| ReLU + MaxPool    | 2 × 2 pooling                | 32 × 3 × 3   |
| Conv4             | 32 filters, 3 × 3, padding 1 | 32 × 3 × 3   |
| Conv5             | 32 filters, 3 × 3, padding 1 | 32 × 3 × 3   |
| Flatten           | 32 × 3 × 3                   | 288          |
| Fully Connected 1 | 288 → 4096                   | 4096         |
| Fully Connected 2 | 4096 → 2048                  | 2048         |
| Fully Connected 3 | 2048 → 1024                  | 1024         |
| Fully Connected 4 | 1024 → 1024                  | 1024         |
| Output Layer      | 1024 → 10                    | 10           |

**Total trainable parameters: 12,769,738**

The final output contains 10 logits, one for each digit class. Softmax is not explicitly applied because `nn.CrossEntropyLoss` operates directly on logits.

### Architecture Flow

```text
Input Image (1 × 28 × 28)
          |
       Conv1
          |
        ReLU
          |
      MaxPool
          |
       Conv2
          |
        ReLU
          |
      MaxPool
          |
       Conv3
          |
        ReLU
          |
      MaxPool
          |
       Conv4
          |
        ReLU
          |
       Conv5
          |
        ReLU
          |
       Flatten
          |
      288 Neurons
          |
     FC1 (4096)
          |
     FC2 (2048)
          |
     FC3 (1024)
          |
     FC4 (1024)
          |
     Output (10)
          |
   Predicted Digit
```

## Technologies Used

| Technology     | Purpose                                   |
| -------------- | ----------------------------------------- |
| Python         | Programming language                      |
| PyTorch        | Deep learning framework                   |
| Torchvision    | MNIST dataset loading and transformations |
| Matplotlib     | Loss visualization                        |
| tqdm           | Training progress tracking                |
| Google Colab   | Initial development and experimentation   |
| VS Code        | Local development                         |
| Git and GitHub | Version control and project hosting       |

## Dataset and Preprocessing

The project uses the MNIST dataset provided by `torchvision.datasets`.

Images are converted into PyTorch tensors using `ToTensor()`.

This transformation:

- Converts images into tensors.
- Changes image dimensions into channel-first format.
- Scales pixel values from the range 0–255 to 0–1.

The dataset is loaded using:

```python
train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)
```

### Data Loading

The dataset is divided into batches using PyTorch's `DataLoader`.

- Batch size: 64
- Training data: shuffled
- Testing data: not shuffled

```python
BATCH_SIZE = 64

train_dataloader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataloader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)
```

## Training Configuration

The following hyperparameters are used:

| Hyperparameter      | Value              |
| ------------------- | ------------------ |
| Optimizer           | Adam               |
| Learning Rate       | 0.001              |
| Loss Function       | Cross Entropy Loss |
| Batch Size          | 64                 |
| Number of Epochs    | 10                 |
| Activation Function | ReLU               |
| Pooling             | MaxPool2d          |
| Output Classes      | 10                 |

### Loss Function

The model uses `nn.CrossEntropyLoss()` to measure the difference between predicted logits and actual digit labels.

### Optimizer

The Adam optimizer updates model parameters using gradients calculated through backpropagation.

```python
loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    params=model.parameters(),
    lr=0.001
)
```

## Training Process

The training process follows these steps:

1. Set the model to training mode using `model.train()`.
2. Load a batch of images and labels.
3. Move the data to the selected computing device.
4. Perform a forward pass through the CNN.
5. Calculate the loss.
6. Clear previously calculated gradients.
7. Perform backpropagation using `loss.backward()`.
8. Update model parameters using `optimizer.step()`.
9. Calculate training accuracy.
10. Repeat for all batches and epochs.

The model automatically selects CUDA when available and otherwise uses the CPU.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

## Evaluation

After training, the model is evaluated on the separate MNIST test dataset.

Evaluation is performed using:

- `model.eval()` to switch the model into evaluation mode.
- `torch.inference_mode()` to disable gradient tracking.
- Cross-entropy loss to measure prediction error.
- Accuracy to measure the percentage of correctly classified images.

Test accuracy is calculated as:

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions} \times 100
\]

The test dataset is not used to update model parameters.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/OjusAnilNaik/Mnist-Neural-Network
cd Mnist-Neural-Network
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python neuralNetwork.py
```

The MNIST dataset will be downloaded automatically if it is not already available locally.

## Project Structure

```text
MNIST-CNN/
│
├── neuralNetwork.py              # CNN architecture and training pipeline
├── requirements.txt      # Project dependencies
├── README.md             # Project documentation
├── .gitignore            # Files excluded from Git
│
└── data/                 # Downloaded MNIST dataset (not tracked by Git)
```

## Results

The model was trained for 5 epochs using the Adam optimizer with a learning rate of 0.001.

| Metric            | Result     |
| ----------------- | ---------- |
| Training Epochs   | 10         |
| Training Accuracy | 99.26%     |
| Test Accuracy     | 98.68%     |
| Total Parameters  | 12,769,738 |

**Note:** Training accuracy and test accuracy are different metrics. The final test accuracy should be measured using the held-out test dataset and added here after evaluation.

**Author:** OJUS ANIL NAIK

**Project:** MNIST Handwritten Digit Classification Using CNN

**Framework:** PyTorch
