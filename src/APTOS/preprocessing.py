import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = r"C:\Users\ratho\Desktop\pnb project\aptos2019-blindness-detection"

IMAGE_FOLDER = os.path.join(ROOT, "train_images")

def preprocess_image(image_path, size=224):

    # Read image
    img = cv2.imread(image_path)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Original dimensions
    h, w = img.shape[:2]

    # Calculate scaling factor
    scale = size / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize while preserving aspect ratio
    img = cv2.resize(img, (new_w, new_h))

    # Create black background
    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    # Center image on canvas
    x = (size - new_w) // 2
    y = (size - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = img

    return canvas


# Select one sample image
filename = os.listdir(IMAGE_FOLDER)[0]

image_path = os.path.join(IMAGE_FOLDER, filename)

processed = preprocess_image(image_path)

# Display original and processed images
original = cv2.imread(image_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(processed)
plt.title("Processed Image (224x224)")
plt.axis("off")

plt.show()

print("Original shape:", original.shape)
print("Processed shape:", processed.shape)