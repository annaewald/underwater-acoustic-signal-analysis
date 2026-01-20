"""
Optional deep learning baseline for spectrogram-based sonar classification.
Not intended as a production-ready model.
"""

import torch
from torch.utils.data import Dataset
import torch.nn as nn
import torch.optim as optim
import numpy as np

class SonarDataset(Dataset):
    """Dataset for sonar spectrograms."""
    def __init__(self, X: np.ndarray, y: np.ndarray, transform=None):
        self.X = X.astype('float32')
        self.y = y.astype('int64')
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        sample = self.X[idx]
        if self.transform:
            sample = self.transform(sample)
        return torch.tensor(sample).unsqueeze(0), torch.tensor(self.y[idx])

class SimpleCNN(nn.Module):
    """Simple CNN for spectrogram classification."""
    def __init__(self, num_classes: int = 2, input_size: int = 32):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.input_size = input_size
        self.fc1 = nn.Linear(16*(input_size//4)**2, 64)  # dynamic flatten
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # flatten dynamically
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train_model(model: nn.Module, dataloader, epochs: int = 5, lr: float = 0.001):
    """Simple training loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
