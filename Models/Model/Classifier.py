import torch
import torch.nn as nn


class ShotClassifier(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=128, num_classes=10, dropout=0.3):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


SHOT_CLASSES = [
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
]


def classify(model, feature_vector):
    model.eval()

    if feature_vector.dim() == 1:
        feature_vector = feature_vector.unsqueeze(0)

    with torch.no_grad():
        logits = model(feature_vector)
        probabilities = torch.softmax(logits, dim=1)
        predicted_index = torch.argmax(probabilities, dim=1).item()

    predicted_class = SHOT_CLASSES[predicted_index]
    return predicted_class, probabilities.squeeze(0)

