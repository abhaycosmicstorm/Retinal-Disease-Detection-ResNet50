import torch
import torch.nn as nn
import numpy as np

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from acrima_dataset import val_loader

device = torch.device("cpu")

# Load model
model = models.resnet50(
    weights=None
)

model.fc = nn.Linear(model.fc.in_features, 1)

model.load_state_dict(
    torch.load(
        "best_acrima_resnet50.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

y_true = []
y_pred = []
y_prob = []

# Evaluation
with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy().flatten())
        y_prob.extend(probabilities.cpu().numpy().flatten())


# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
specificity = recall_score(y_true, y_pred, pos_label=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
auc = roc_auc_score(y_true, y_prob)

cm = confusion_matrix(y_true, y_pred)

print("\nACRIMA VALIDATION RESULTS")
print("-------------------------")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Sensitivity:", round(recall, 4))
print("Specificity:", round(specificity, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nRows = Actual, Columns = Predicted")
print("Class 0 = Normal")
print("Class 1 = Glaucoma")