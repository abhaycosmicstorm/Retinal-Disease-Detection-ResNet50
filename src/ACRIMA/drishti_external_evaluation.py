import os
import torch
import torch.nn as nn
import cv2
import pandas as pd

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)

# Device
device = torch.device("cpu")

# Paths
BASE = r"C:\Users\ratho\Desktop\pnb project"

TEST_BASE = os.path.join(
    BASE,
    "archive (3)",
    "Test-20211018T060000Z-001",
    "Test",
    "Images"
)

CHECKPOINT = os.path.join(
    BASE,
    "best_acrima_resnet50.pth"
)

# Same preprocessing as ACRIMA
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Dataset
class DrishtiDataset(Dataset):

    def __init__(self):
        self.samples = []

        for folder, label in [
            ("normal", 0),
            ("glaucoma", 1)
        ]:

            folder_path = os.path.join(TEST_BASE, folder)

            for file in os.listdir(folder_path):

                if file.lower().endswith((".png", ".jpg", ".jpeg")):

                    image_path = os.path.join(folder_path, file)

                    self.samples.append(
                        (image_path, label)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(image)
        image = transform(image)

        return image, label


# Load dataset
dataset = DrishtiDataset()

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("Total test images:", len(dataset))


# Load model
model = models.resnet50(weights=None)

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 1)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model = model.to(device)
model.eval()

print("ACRIMA checkpoint loaded successfully!")


# Predictions
actual = []
predicted = []
probabilities = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        probs = torch.sigmoid(outputs).squeeze(1)

        preds = (probs >= 0.5).int()

        actual.extend(labels.numpy())
        predicted.extend(preds.cpu().numpy())
        probabilities.extend(probs.cpu().numpy())


# Metrics
print("\n========== DRISHTI EXTERNAL EVALUATION ==========")

print("Accuracy:",
      accuracy_score(actual, predicted))

print("Precision:",
      precision_score(actual, predicted, zero_division=0))

print("Sensitivity:",
      recall_score(actual, predicted, zero_division=0))

cm = confusion_matrix(actual, predicted, labels=[0, 1])

TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]
TP = cm[1][1]

specificity = TN / (TN + FP)

print("Specificity:", specificity)

print("F1 Score:",
      f1_score(actual, predicted, zero_division=0))

print("ROC-AUC:",
      roc_auc_score(actual, probabilities))


print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    target_names=["Normal", "Glaucoma"],
    zero_division=0
))

import numpy as np

print("\n========== PROBABILITY ANALYSIS ==========")

probabilities = np.array(probabilities)

print("Minimum probability:", probabilities.min())
print("Maximum probability:", probabilities.max())
print("Mean probability:", probabilities.mean())
print("Median probability:", np.median(probabilities))

print("\nProbability ranges:")

print("0.0 - 0.2:", np.sum(probabilities < 0.2))
print("0.2 - 0.4:", np.sum((probabilities >= 0.2) & (probabilities < 0.4)))
print("0.4 - 0.5:", np.sum((probabilities >= 0.4) & (probabilities < 0.5)))
print("0.5 - 0.6:", np.sum((probabilities >= 0.5) & (probabilities < 0.6)))
print("0.6 - 0.8:", np.sum((probabilities >= 0.6) & (probabilities < 0.8)))
print("0.8 - 1.0:", np.sum(probabilities >= 0.8))

import numpy as np

actual = np.array(actual)
probabilities = np.array(probabilities)

normal_probs = probabilities[actual == 0]
glaucoma_probs = probabilities[actual == 1]

print("\n========== CLASS-WISE PROBABILITY ANALYSIS ==========")

print("Normal images:")
print("Mean:", normal_probs.mean())
print("Minimum:", normal_probs.min())
print("Maximum:", normal_probs.max())

print("\nGlaucoma images:")
print("Mean:", glaucoma_probs.mean())
print("Minimum:", glaucoma_probs.min())
print("Maximum:", glaucoma_probs.max())