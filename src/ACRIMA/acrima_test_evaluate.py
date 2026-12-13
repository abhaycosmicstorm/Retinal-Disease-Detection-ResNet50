import torch
import torch.nn as nn

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from acrima_dataset import test_loader

device = torch.device("cpu")

# Load saved model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 1)

model.load_state_dict(
    torch.load("best_acrima_resnet50.pth", map_location=device)
)

model = model.to(device)
model.eval()

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy().flatten())
        y_prob.extend(probabilities.cpu().numpy().flatten())

# Calculate metrics
print("\nACRIMA FINAL TEST RESULTS")
print("-------------------------")

print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))

print("Precision:", round(
    precision_score(y_true, y_pred, zero_division=0), 4
))

print("Sensitivity:", round(
    recall_score(y_true, y_pred, zero_division=0), 4
))

print("Specificity:", round(
    recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_true, y_pred, zero_division=0), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_true, y_prob), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))