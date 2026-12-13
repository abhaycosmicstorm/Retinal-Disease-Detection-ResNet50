import torch
import torch.nn as nn
import torch.optim as optim
import time

from torchvision import models
from acrima_dataset import train_loader, val_loader

# CPU
device = torch.device("cpu")

# Load ResNet50
model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

# Freeze backbone
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 1)

model = model.to(device)

# Loss function
pos_weight = torch.tensor([0.7798], device=device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Optimizer
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

EPOCHS = 3
best_val_loss = float("inf")

for epoch in range(EPOCHS):

    start_time = time.time()

    # ---------------- TRAINING ----------------
    model.train()

    train_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---------------- VALIDATION ----------------
    model.eval()

    val_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    elapsed = (time.time() - start_time) / 60

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Time: {elapsed:.2f} minutes")

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "best_acrima_resnet50.pth"
        )

        print("Best model saved!")

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)