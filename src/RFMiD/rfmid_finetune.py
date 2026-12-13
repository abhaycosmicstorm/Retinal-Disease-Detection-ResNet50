import torch
import torch.nn as nn
import torch.optim as optim

import time
import numpy as np

from torchvision import models
from sklearn.metrics import f1_score

from rfmid_dataset import train_loader, val_loader


device = torch.device("cpu")

print("Using device:", device)


# Load ResNet50 architecture
model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features, 3
)

# Load our previous best model
model.load_state_dict(
    torch.load(
        "best_rfmid_resnet50.pth",
        map_location=device
    )
)

print("Previous best model loaded!")


# Freeze all layers
for param in model.parameters():
    param.requires_grad = False


# Unfreeze layer4
for param in model.layer4.parameters():
    param.requires_grad = True


# Unfreeze classification head
for param in model.fc.parameters():
    param.requires_grad = True


model = model.to(device)


# Loss function
pos_weight = torch.tensor(
    [4.1892, 5.6494, 4.9305],
    dtype=torch.float32
).to(device)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# Different learning rates
optimizer = optim.Adam([
    {
        "params": model.layer4.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.fc.parameters(),
        "lr": 0.0001
    }
])


EPOCHS = 2

best_f1 = 0.0

diseases = ["DR", "ODC", "MH"]


for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()

    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation
    model.eval()

    val_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).int()

            all_labels.extend(labels.cpu().numpy())

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    val_loss /= len(val_loader)

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)


    disease_f1 = []

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for i, disease in enumerate(diseases):

        f1 = f1_score(
            all_labels[:, i],
            all_predictions[:, i],
            zero_division=0
        )

        disease_f1.append(f1)

        print(f"{disease} F1-score: {f1:.4f}")


    macro_f1 = np.mean(disease_f1)

    elapsed = (time.time() - start_time) / 60

    print("Training Loss:", round(train_loss, 4))
    print("Validation Loss:", round(val_loss, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Time:", round(elapsed, 2), "minutes")


    if macro_f1 > best_f1:

        best_f1 = macro_f1

        torch.save(
            model.state_dict(),
            "best_rfmid_resnet50_finetuned.pth"
        )

        print("Fine-tuned model saved!")


print("\nFine-tuning completed!")

print("Best Fine-tuned Macro F1:", round(best_f1, 4))