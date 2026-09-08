import torch
from torchvision.models import efficientnet_b0

model = efficientnet_b0(weights = "DEFAULT")
print(model)


from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

weights = EfficientNet_B0_Weights.DEFAULT

model = efficientnet_b0(weights=weights)

image = Image.open("test.jpeg")
print(image.size)   # 224,224

preprocess = weights.transforms()
image_tensor = preprocess(image)
print(image_tensor.shape) # 3,224,224

#adding batch size [batchsize, channels, width, height]
image_tensor = image_tensor.unsqueeze(0)
print(image_tensor.shape) # 1,3,224,224


"""
with torch.no_grad():
    output = model(image_tensor)
    print(output.shape)
    # yaha it gives [1,1000] because efficientnet imagenet
    classifier hai and 1000 classes dega
    so remove classifier to get feature
    """

model.classifier = torch.nn.Identity()
with torch.no_grad():
    features = model(image_tensor)
print(features.shape)  #[1,1280]
