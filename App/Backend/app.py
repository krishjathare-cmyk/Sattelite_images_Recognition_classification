from flask import Flask,jsonify,request
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path

app= Flask(__name__)
CORS(app)

NUM_CLASSES = 10
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"


def build_model_v1():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_model_v2():
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, NUM_CLASSES),
    )
    return model


def build_model_v3():
    model = models.resnet50(weights=None)
    model.layer4 = nn.Identity()
    model.fc = nn.Sequential(
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, NUM_CLASSES),
    )
    return model


def build_model_v4():
    model = models.resnet50(weights=None)
    model.layer4 = nn.Identity()
    model.fc = nn.Sequential(
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, NUM_CLASSES),
    )
    return model


class MyCNN(nn.Module):
    def __init__(self):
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
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256 * 16 * 16, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def load_model(model, checkpoint_path):
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_all_models():
    return {
        "model_1": load_model(build_model_v1(), CHECKPOINT_DIR / "V1.pt"),
        "model_2": load_model(build_model_v2(), CHECKPOINT_DIR / "V2.pt"),
        "model_3": load_model(build_model_v3(), CHECKPOINT_DIR / "V3.pt"),
        "model_4": load_model(build_model_v4(), CHECKPOINT_DIR / "V4.pt"),
        "model_5": load_model(MyCNN(), CHECKPOINT_DIR / "my_model.pt"),
    }


LOADED_MODELS = load_all_models()


@app.route("/")
def home():
    return "Flask Api is running"

@app.route("/predict", methods=["POST"])

def predict():

    class_names=['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake']
    if "image" not in request.files:
        return jsonify({"error": "No image received"}), 400
    
    file=request.files["image"]
    image=Image.open(file.stream).convert('RGB')
    resnet_transform= transforms.Compose([
        transforms.Resize([224,224],antialias= True),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
    ])
    cnn_transform= transforms.Compose([
        transforms.Resize([256,256],antialias= True),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
    ])
    resnet_image=resnet_transform(image).unsqueeze(0)
    cnn_image=cnn_transform(image).unsqueeze(0)


    def results(model,image):
        model.eval()
        with torch.no_grad():
            logits=model(image)
            prob=torch.softmax(logits,dim=1)
            top_prob,top_ids=prob.max(dim=1)

        return class_names[top_ids.item()],top_prob.item()

    c1,p1= results(LOADED_MODELS["model_1"],resnet_image)
    c2,p2= results(LOADED_MODELS["model_2"],resnet_image)
    c3,p3= results(LOADED_MODELS["model_3"],resnet_image)
    c4,p4= results(LOADED_MODELS["model_4"],resnet_image)
    c5,p5= results(LOADED_MODELS["model_5"],cnn_image)

    return jsonify({
        "model_1": {"prediction": c1, "probability": p1},
        "model_2": {"prediction": c2, "probability": p2},
        "model_3": {"prediction": c3, "probability": p3},
        "model_4": {"prediction": c4, "probability": p4},
        "model_5": {"prediction": c5, "probability": p5},
})

if __name__ == "__main__":
    app.run(debug=True, port=5000)  
