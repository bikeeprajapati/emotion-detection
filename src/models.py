import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

class EmotionModel:
    def __init__(self, checkpoint_path="models/fer2013_resnet18.pth"):
        self.emotions = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

        # Load ResNet18
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(512, 7)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("net", checkpoint)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        # Transform: grayscale to 3-channel, normalize
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3,1,1)),
            transforms.Normalize([0.5], [0.5])
        ])

    def predict(self, face_img):
        img = Image.fromarray(face_img).convert("L")
        img = self.transform(img).unsqueeze(0)
        with torch.no_grad():
            out = self.model(img)
            _, pred = torch.max(out, 1)
        return self.emotions[pred.item()]

emotion_model = EmotionModel()
