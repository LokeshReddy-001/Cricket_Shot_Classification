import torch
from torchvision.models import efficientnet_b0,EfficientNet_B0_Weights

weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights = weights) #pretrained

#removing classifier
model.classifier = torch.nn.Identity()

#freeze
for param in model.parameters():
    param.requires_grad = False

model.eval()

def extract_features(frames):
    """
    frames shape:
    (B, 30, 3, 224, 224)
    returns:
    (B, 30, 1280)
    """
    B, T, C, H, W = frames.shape
    frames = frames.view(B * T, C, H, W) #[batch*frame,channel,height,width]

    with torch.no_grad():
        features = model(frames)

    features = features.view(B, T, 1280)

    return features