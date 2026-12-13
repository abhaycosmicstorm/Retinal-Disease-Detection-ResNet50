import os
import cv2
import torch
import numpy as np
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Dataset paths
BASE_PATH = r"C:\Users\ratho\Desktop\pnb project\RFMiD"

IMAGE_PATH = os.path.join(
    BASE_PATH,
    "Training_Set",
    "Training_Set",
    "Training"
)

TRAIN_CSV = "rfmid_train.csv"
VAL_CSV = "rfmid_val.csv"


# Image transformations
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((384, 384)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class RFMiDDataset(Dataset):

    def __init__(self, csv_file):

        self.df = pd.read_csv(csv_file)

        self.diseases = ["DR", "ODC", "MH"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = int(row["ID"])

        image_file = os.path.join(
            IMAGE_PATH,
            str(image_id) + ".png"
        )

        image = cv2.imread(image_file)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = transform(image)

        labels = row[self.diseases].values.astype(np.float32)

        labels = torch.tensor(labels)

        return image, labels


# Create datasets
train_dataset = RFMiDDataset(TRAIN_CSV)
val_dataset = RFMiDDataset(VAL_CSV)


# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


# Verify
images, labels = next(iter(train_loader))

print("RFMiD Dataset Prepared Successfully!")

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("\nSample labels:")
print(labels[:5])

print("\nImage minimum:", images.min().item())
print("Image maximum:", images.max().item())