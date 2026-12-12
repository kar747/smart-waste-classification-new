
"""Train a CNN model using a custom training loop."""

import torch
import torch.nn as nn
import torch.optim as optim

from model_baseline import WasteCNN
from model_deeper import WasteCNN2


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100 * correct / total


def evaluate(model, loader, criterion, device):

    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


def train_model(model, train_loader, val_loader, epochs=10, learning_rate=0.001):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss {train_loss:.4f}, "
            f"Train Acc {train_acc:.2f}%, "
            f"Val Loss {val_loss:.4f}, "
            f"Val Acc {val_acc:.2f}%"
        )

    return model


if __name__ == "__main__":
    print("Training module is ready.")
    print("Available models: WasteCNN and WasteCNN2")
