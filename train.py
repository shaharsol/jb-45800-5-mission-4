import torch
from torch import nn
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms, models
from pathlib import Path


DATA_DIR = Path("data")
MODEL_PATH = "car_brand_model.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")


train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


base_dataset = datasets.ImageFolder(
    root=DATA_DIR
)

class_names = base_dataset.classes
num_classes = len(class_names)

print(f"Found {len(base_dataset)} images")
print(f"Found {num_classes} car brands:")
print(class_names)


train_size = int(0.8 * len(base_dataset))
val_size = len(base_dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_subset, val_subset = random_split(
    base_dataset,
    [train_size, val_size],
    generator=generator
)


class DatasetWithTransform(Dataset):

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):

        image, label = self.subset[index]

        if self.transform:
            image = self.transform(image)

        return image, label


train_dataset = DatasetWithTransform(
    train_subset,
    train_transform
)

val_dataset = DatasetWithTransform(
    val_subset,
    val_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(
    weights=weights
)

for param in model.parameters():
    param.requires_grad = False


for param in model.layer4.parameters():
    param.requires_grad = True


model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model = model.to(device)


print()
print("Model: ResNet18")
print("Fine-tuning: layer4 + fc")
print()


loss_fn = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(
    filter(
        lambda parameter: parameter.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)

best_accuracy = 0.0


for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0


    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(images)


        loss = loss_fn(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        train_loss += loss.item()


        predictions = outputs.argmax(
            dim=1
        )


        train_correct += (
            predictions == labels
        ).sum().item()


        train_total += labels.size(0)


    train_accuracy = (
        100 * train_correct / train_total
    )


    average_train_loss = (
        train_loss / len(train_loader)
    )


    model.eval()

    val_correct = 0
    val_total = 0


    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)


            outputs = model(images)


            predictions = outputs.argmax(
                dim=1
            )


            val_correct += (
                predictions == labels
            ).sum().item()


            val_total += labels.size(0)


    val_accuracy = (
        100 * val_correct / val_total
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy


        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": IMAGE_SIZE
            },
            MODEL_PATH
        )


        print(
            f"New best model saved: "
            f"{val_accuracy:.2f}%"
        )

print()
print("Training finished!")

print(
    f"Best validation accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"Model saved to: "
    f"{MODEL_PATH}"
)