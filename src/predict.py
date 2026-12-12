
"""Predict the waste category of a new image."""

import torch
from PIL import Image
from torchvision import transforms


def predict_image(model, image_path, class_names, device):

    model.eval()

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_index = probabilities.argmax(dim=1).item()

    predicted_class = class_names[predicted_index]
    confidence = probabilities[0, predicted_index].item() * 100

    print("Predicted waste category:", predicted_class)
    print("Confidence:", round(confidence, 2), "%")

    return predicted_class, confidence
