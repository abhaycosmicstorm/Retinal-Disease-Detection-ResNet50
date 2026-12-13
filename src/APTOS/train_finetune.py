import torch
import torch.nn as nn
import torch.optim as optim
import time

from dataset import train_loader, val_loader, class_weights
from model import model

# Device
device = torch.device("cpu")
model = model.to(device)

# Load our previously trained baseline
model.load_state_dict(
    torch.load("best_resnet50.pth", map_location=device)
)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the final ResNet block
for param in model.layer4.parameters():
    param.requires_grad = True

# Unfreeze classification layer
for param in model.fc.parameters():
    param.requires_grad = True

# Display trainable parameters
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print("Trainable parameters:", trainable_params)
print("Training device:", device)

print("Layer4 trainable:", any(p.requires_grad for p in model.layer4.parameters()))
print("FC trainable:", any(p.requires_grad for p in model.fc.parameters()))

# Loss function
criterion = nn.CrossEntropyLoss(
    weight=class_weights.to(device)
)

# Different learning rates
optimizer = optim.Adam([
    {"params": model.layer4.parameters(), "lr": 0.00001},
    {"params": model.fc.parameters(), "lr": 0.0001}
])

EPOCHS = 3
best_accuracy = 0.0

SAVE_PATH = "best_resnet50_finetuned.pth"

for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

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

        if (batch_idx + 1) % 50 == 0:
            print(
                f"Epoch {epoch+1}, "
                f"Batch {batch_idx+1}/{len(train_loader)}"
            )

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)

    # Validation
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

    epoch_time = time.time() - start_time

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print(f"Time Taken: {epoch_time/60:.2f} minutes")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(model.state_dict(), SAVE_PATH)

        print("Best fine-tuned model saved!")

print("\nFine-tuning completed!")
print("Best Validation Accuracy:", best_accuracy)