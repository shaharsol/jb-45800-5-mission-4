import torch
from torch import nn
from torchvision import transforms
from PIL import Image
from pathlib import Path


MODEL_PATH = "car_brand_model.pth"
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


class CarBrandCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(
                128 * (IMAGE_SIZE // 8) * (IMAGE_SIZE // 8),
                256
            ),

            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CarBrandCNN(num_classes)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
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