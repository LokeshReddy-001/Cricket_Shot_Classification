import torch
from classifier import ShotClassifier, classify


# Create the classifier
model = ShotClassifier(
    input_dim=256,
    hidden_dim=128,
    num_classes=10,
    dropout=0.3
)


# Generate a dummy 256-dimensional feature vector
dummy_feature = torch.randn(256)


# Classify the dummy vector
predicted_class, probabilities = classify(
    model,
    dummy_feature
)


print("Predicted shot:", predicted_class)

print("\nClass probabilities:")

for shot, probability in zip(
    [
        "Cover Drive",
        "Defensive",
        "Flick",
        "Hook",
        "Late Cut",
        "Lofted",
        "Pull",
        "Square Cut",
        "Straight Drive",
        "Sweep"
    ],
    probabilities
):
    print(f"{shot:15s}: {probability.item():.4f}")