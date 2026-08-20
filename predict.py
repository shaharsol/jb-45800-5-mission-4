import torch
from torch import nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import sys

MODEL_PATH = "car_brand_model.pth"

if len(sys.argv) > 1:
    IMAGE_PATH = Path(sys.argv[1])
else:
    IMAGE_PATH = Path("predict_images/test.jpg")

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]
IMAGE_SIZE = checkpoint["image_size"]

num_classes = len(class_names)


model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


image = Image.open(
    IMAGE_PATH
).convert("RGB")

image = transform(image)
image = image.unsqueeze(0)
image = image.to(device)


with torch.inference_mode():

    logits = model(image)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    confidence, predicted_class = torch.max(
        probabilities,
        dim=1
    )


brand = class_names[
    predicted_class.item()
]

confidence = confidence.item() * 100


print()
print("------------------------")
print("CAR BRAND PREDICTION")
print("------------------------")

print(f"Brand: {brand}")
print(f"Confidence: {confidence:.2f}%")