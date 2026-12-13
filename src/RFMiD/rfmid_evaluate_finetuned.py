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

from rfmid_dataset import val_loader


# Device
device = torch.device("cpu")


# Load model architecture
model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features, 3
)

# Load best checkpoint
model.load_state_dict(
    torch.load(
        "best_rfmid_resnet50_finetuned.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("Best RFMiD model loaded successfully!")


diseases = ["DR", "ODC", "MH"]

all_labels = []
all_probabilities = []


# Predictions
with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        all_labels.extend(labels.numpy())

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_labels = np.array(all_labels)
all_probabilities = np.array(all_probabilities)

all_predictions = (
    all_probabilities >= 0.5
).astype(int)


# Evaluate each disease
for i, disease in enumerate(diseases):

    y_true = all_labels[:, i]

    y_pred = all_predictions[:, i]

    y_prob = all_probabilities[:, i]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    sensitivity = recall_score(
        y_true, y_pred, zero_division=0
    )

    specificity = tn / (tn + fp)

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_true, y_prob)


    print("\n" + "=" * 40)

    print("Disease:", disease)

    print("=" * 40)

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Sensitivity:", round(sensitivity, 4))

    print("Specificity:", round(specificity, 4))

    print("F1-score:", round(f1, 4))

    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")

    print([[tn, fp], [fn, tp]])


print("\nEvaluation completed!")