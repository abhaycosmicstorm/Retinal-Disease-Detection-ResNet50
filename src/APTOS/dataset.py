
import os
import cv2
import torch
import pandas as pd
import numpy as np

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


ROOT = r"C:\Users\ratho\Desktop\pnb project\aptos2019-blindness-detection"

IMAGE_FOLDER = os.path.join(ROOT, "train_images")
CSV_PATH = os.path.join(ROOT, "train.csv")

IMAGE_SIZE = 384
BATCH_SIZE = 8


# 1. Load CSV
df = pd.read_csv(CSV_PATH)


# 2. Split training and validation data
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["diagnosis"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# 3. Calculate class weights
classes = np.array([0, 1, 2, 3, 4])

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["diagnosis"].values
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\nClass weights:")

for i, weight in enumerate(class_weights):
    print(f"Class {i}: {weight.item():.4f}")


# 4. Image preprocessing
def preprocess_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    mask = gray > 10

    coords = np.argwhere(mask)

    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        img = img[y_min:y_max+1, x_min:x_max+1]

    h, w = img.shape[:2]

    scale = IMAGE_SIZE / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img = cv2.resize(img, (new_w, new_h))

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    x = (IMAGE_SIZE - new_w) // 2
    y = (IMAGE_SIZE - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = img

    return canvas


# 5. Create custom Dataset
class APTOSDataset(Dataset):

    def __init__(self, dataframe):

        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_name = row["id_code"] + ".png"

        image_path = os.path.join(IMAGE_FOLDER, image_name)

        image = preprocess_image(image_path)

        # Convert to [0, 1]
        image = image.astype(np.float32) / 255.0

        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        image = (image - mean) / std

        # Convert HWC to CHW
        image = np.transpose(image, (2, 0, 1))

        image = torch.tensor(image, dtype=torch.float32)

        label = torch.tensor(
            int(row["diagnosis"]),
            dtype=torch.long
        )

        return image, label


# 6. Create datasets
train_dataset = APTOSDataset(train_df)
val_dataset = APTOSDataset(val_df)


# 7. Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# 8. Test one batch
images, labels = next(iter(train_loader))

print("\nBatch verification:")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image minimum:", images.min().item())
print("Image maximum:", images.max().item())
print("Labels:", labels.tolist())

print("\nDataset preparation successful!")