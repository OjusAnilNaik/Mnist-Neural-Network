# Import libraries
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets
from torchvision import transforms
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import random
import requests
from pathlib import Path
from tqdm.auto import tqdm


# Creating and downloading the MNIST dataset
train_data = datasets.MNIST(
    root = "data",
    train = True,
    download = True,
    transform = ToTensor(),
    target_transform = None
)

test_data = datasets.MNIST(
    root = "data",
    train = False,
    download = True,
    transform = ToTensor(),
    target_transform = None
)


# Write Device Agnostic Code
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# Create DataLoaders
BATCH_SIZE = 64

train_dataloader = DataLoader(
    dataset=train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataloader = DataLoader(
    dataset=test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Training batches: {len(train_dataloader)}")
print(f"Testing batches: {len(test_dataloader)}")


# Get one batch of training data
train_features, train_labels = next(iter(train_dataloader))

print("Image shape:", train_features.shape)
print("Label shape:", train_labels.shape)



class MNIST_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Convolutional Layer 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolutional Layer 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolutional Layer 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolutional Layer 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        # Convolutional Layer 5
        self.conv5 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        # Flatten
        self.flatten = nn.Flatten()

        # Fully Connected Layers
        self.fc1 = nn.Linear(288, 4096)
        self.fc2 = nn.Linear(4096, 2048)
        self.fc3 = nn.Linear(2048, 1024)
        self.fc4 = nn.Linear(1024, 1024)

        # Output Layer
        self.output = nn.Linear(1024, 10)

    def forward(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        x = self.flatten(x)

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))

        x = self.output(x)

        return x


# Create model instance and move it to GPU/CPU
model = MNIST_CNN().to(device)
print(model)


# Get one batch of images
images, labels = next(iter(train_dataloader))

# Move images to device
images = images.to(device)

# Forward propagation
output = model(images)

print("Input shape:", images.shape)
print("Output shape:", output.shape)


total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)
print(f"Total trainable parameters: {total_params:,}")


# Define loss function
loss_fn = nn.CrossEntropyLoss()


# Define optimizer
optimizer = torch.optim.Adam(
    params=model.parameters(),
    lr=0.001
)



# Training the CNN
epochs = 10

for epoch in range(epochs):

    model.train()

    train_loss = 0
    correct = 0
    total = 0

    # Iterate through training batches
    for X, y in tqdm(train_dataloader):

        # Move data to GPU/CPU
        X = X.to(device)
        y = y.to(device)

        # 1. Forward propagation
        y_pred = model(X)

        # 2. Calculate loss
        loss = loss_fn(y_pred, y)

        # 3. Reset gradients
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Update model parameters
        optimizer.step()

        # Track loss
        train_loss += loss.item()

        # Calculate accuracy
        predicted = torch.argmax(y_pred, dim=1)

        correct += (predicted == y).sum().item()
        total += y.size(0)

    # Calculate epoch metrics
    avg_loss = train_loss / len(train_dataloader)
    accuracy = 100 * correct / total

    print(f"\nEpoch: {epoch+1}/{epochs}")
    print(f"Training Loss: {avg_loss:.4f}")
    print(f"Training Accuracy: {accuracy:.2f}%")


# Evaluation mode
model.eval()
test_loss = 0
correct = 0
total = 0
with torch.inference_mode():
    for X, y in tqdm(test_dataloader):

        X = X.to(device)
        y = y.to(device)

        # Predictions
        y_pred = model(X)

        # Calculate loss
        loss = loss_fn(y_pred, y)
        test_loss += loss.item()

        # Calculate accuracy
        predicted = torch.argmax(y_pred, dim=1)

        correct += (predicted == y).sum().item()
        total += y.size(0)

test_accuracy = 100 * correct / total
avg_test_loss = test_loss / len(test_dataloader)

print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%")


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

all_preds = []
all_labels = []

model.eval()

with torch.inference_mode():
    for X, y in test_dataloader:
        X = X.to(device)
        y_pred = model(X)
        preds = torch.argmax(y_pred, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.numpy())

cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

disp.plot(cmap="Blues")
plt.title("MNIST Test Confusion Matrix")
plt.show()