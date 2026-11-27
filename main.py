from tkinter import Image

import torch
import torch.nn as nn
import torch.optim as optim
import uvicorn
from fastapi import FastAPI, UploadFile, File
from torchvision import datasets, transforms, io
from torch.utils.data import DataLoader, random_split
import zipfile
import os


class EuroSAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

app = FastAPI()
model = EuroSAT()
model.load_state_dict(torch.load('model.pth', map_location='cpu', weights_only=True))
classes=['AnnualCrop',
 'Forest',
 'HerbaceousVegetation',
 'Highway',
 'Industrial',
 'Pasture',
 'PermanentCrop',
 'Residential',
 'River',
 'SeaLake']

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = transforms(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        prediction = outputs.argmax(dim=1).item()
    return {'prediction': classes[prediction], 'class_index': prediction}

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)