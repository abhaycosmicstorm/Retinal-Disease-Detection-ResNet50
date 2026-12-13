
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os

from dataset import train_loader, val_loader, class_weights
from model import model


# 1. Device
device = torch.device("cpu")

model = model.to(device)

print("Training device:", device)


# 2. Loss function
criterion = nn.CrossEntropyLoss(
    weight=class_weights.to(device)
)


# 3. Optimizer
optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)


# 4. Training settings
EPOCHS = 5

best_accuracy = 0.0

SAVE_PATH = "best_resnet50.pth"


# 5. Training loop
for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    train_loss = running_loss / len(train_loader)


    # 6. Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)

            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    val_loss = val_loss / len(val_loader)


    # 7. Time
    epoch_time = time.time() - start_time


    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    print(f"Time Taken: {epoch_time/60:.2f} minutes")


    # 8. Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(model.state_dict(), SAVE_PATH)

        print("Best model saved!")


print("\nTraining completed!")

print("Best Validation Accuracy:", best_accuracy)
