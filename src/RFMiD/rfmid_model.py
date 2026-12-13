import torch
import torch.nn as nn
from torchvision import models


# Load pretrained ResNet50
model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)


# Freeze all pretrained layers
for param in model.parameters():
    param.requires_grad = False


# Replace final classification layer
input_features = model.fc.in_features

model.fc = nn.Linear(input_features, 3)


# Display model information
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("RFMiD ResNet50 Model")

print("\nClassification layer:")
print(model.fc)

print("\nTotal parameters:", total_params)
print("Trainable parameters:", trainable_params)


# Test model output
dummy_input = torch.randn(1, 3, 384, 384)

output = model(dummy_input)

print("\nOutput shape:", output.shape)

print("\nModel created successfully!")