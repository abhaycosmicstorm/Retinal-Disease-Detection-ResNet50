import torch
import torch.nn as nn
from torchvision import models

# Load pretrained ResNet50
model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

# Freeze all parameters
for param in model.parameters():
    param.requires_grad = False

# Replace final fully connected layer
num_features = model.fc.in_features

model.fc = nn.Linear(num_features, 1)

# Check trainable parameters
total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

# Test model output
dummy_input = torch.randn(1, 3, 384, 384)

with torch.no_grad():
    output = model(dummy_input)

print("Output shape:", output.shape)
print("Raw output:", output)