import torch
import numpy as np

from model import model
from dataset import val_loader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)

# Device
device = torch.device("cpu")

# Load best model
model = model.to(device)

model.load_state_dict(
    torch.load("best_resnet50_finetuned.pth", map_location=device)
)

model.eval()

y_true = []
y_pred = []

print("Evaluating best model...")

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.numpy())


# Accuracy
accuracy = accuracy_score(y_true, y_pred)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

# Classification Report
report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ],
    zero_division=0
)

# Quadratic Weighted Kappa
qwk = cohen_kappa_score(
    y_true,
    y_pred,
    weights="quadratic"
)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

print("Quadratic Weighted Kappa:", round(qwk, 4))