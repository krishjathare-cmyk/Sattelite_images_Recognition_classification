# Satellite Images Recognition Classification

This project classifies EuroSAT Sentinel-2 satellite image tiles into 10 land-cover classes:

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

The work combines model training notebooks, saved PyTorch checkpoints, a Python inference API, and a React frontend for uploading a satellite image and comparing predictions from multiple trained models.

## What I Did

I trained and compared different image classification models on the EuroSAT dataset. The main notebook, `eurosat_finetune.ipynb`, fine-tunes ResNet50-based variants and saves their weights into the app backend. The second notebook, `fine_tune.ipynb`, trains a custom CNN baseline to compare against the ResNet models.

The training workflow included:

- Loading the EuroSAT dataset with 27,000 RGB satellite images.
- Splitting the dataset into 21,600 training images and 5,400 validation images.
- Applying image transforms, resizing, normalization, and batching.
- Training multiple architecture variants.
- Saving trained weights for use in the backend API.
- Building a frontend that lets a user upload a satellite image and view predictions.

## Model Variants

The app compares five models:

| Model | Architecture | Description |
| --- | --- | --- |
| V1 | ResNet50 + linear head | Baseline fine-tuned ResNet50 classifier |
| V2 | ResNet50 + MLP head | Adds a hidden layer, ReLU, and dropout |
| V3 | ResNet50 without layer4 + MLP | Uses a lighter ResNet feature extractor |
| V4 | ResNet50 without layer4 + deeper MLP | Uses a deeper dropout classifier head |
| V5 | Custom CNN | A smaller convolutional baseline from `fine_tune.ipynb` |

## Results

The ResNet models performed very strongly on the EuroSAT validation set. V1 achieved the best validation accuracy.

| Variant | Train Accuracy | Validation Accuracy | Gap |
| --- | ---: | ---: | ---: |
| V1 | 97.99% | 98.50% | -0.51% |
| V2 | 97.81% | 98.24% | -0.44% |
| V3 | 97.34% | 97.72% | -0.38% |
| V4 | 97.06% | 97.80% | -0.74% |
| V5 Custom CNN | 92.11% training accuracy | 86.83% validation accuracy shown in app | - |

Training logs from `eurosat_finetune.ipynb` show that all four ResNet variants reached around 97.7% to 98.5% validation accuracy after three epochs. The custom CNN reached 92.11% training accuracy after ten epochs, which was useful as a baseline but did not generalize as strongly as the ResNet models.

## Website Outlook

The web app is a React + Vite frontend connected to the Python backend.

The interface includes:

- A satellite-themed dashboard named **Intelligent Vision**.
- An upload panel for selecting a satellite image.
- A live image preview card.
- A **Run Prediction** button that sends the image to the backend.
- A highest-probability prediction summary.
- Per-model prediction cards showing each model's predicted class and probability.
- Project, model, and validation summary sections.

The frontend sends the uploaded image as `FormData` to the backend `/predict` route. The backend returns JSON predictions from all five models, and the frontend sorts them by probability so the strongest prediction is shown first.

## API Creation

I first created a minimal FastAPI starter to understand the API setup:

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Hello Krish"}
```

For the final app, I used a Flask API because it integrates simply with image upload handling and the React frontend. The backend loads all saved PyTorch checkpoints when the server starts, then exposes:

- `GET /` to confirm the API is running.
- `POST /predict` to accept an uploaded image and return predictions.

The prediction route:

1. Receives the uploaded image.
2. Converts it to RGB.
3. Applies the required image transforms.
4. Runs inference through the four ResNet variants and the custom CNN.
5. Returns the predicted class and confidence for each model.

## Project Structure

```text
.
├── App/
│   ├── Backend/
│   │   ├── app.py
│   │   ├── requirements.txt
│   │   └── checkpoints/
│   │       ├── V1.pt
│   │       ├── V2.pt
│   │       ├── V3.pt
│   │       ├── V4.pt
│   │       └── my_model.pt
│   └── frontend/
│       ├── package.json
│       ├── package-lock.json
│       ├── index.html
│       ├── vite.config.js
│       ├── public/
│       └── src/
├── eurosat_finetune.ipynb
├── fine_tune.ipynb
└── README.md
```

## How To Start The Project

### 1. Clone the repository

```bash
git clone https://github.com/krishjathare-cmyk/Sattelite_images_Recognition_classification.git
cd Sattelite_images_Recognition_classification
```

### 2. Start the backend

```bash
cd App/Backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The backend starts on:

```text
http://127.0.0.1:5000
```

### 3. Start the frontend

Open a second terminal:

```bash
cd App/frontend
npm install
npm run dev
```

The frontend starts on the local Vite URL, usually:

```text
http://localhost:5173
```

### 4. Run a prediction

1. Open the frontend in the browser.
2. Upload a satellite image.
3. Click **Run Prediction**.
4. Review the highest-probability prediction and the per-model results.

## Notebooks

- `eurosat_finetune.ipynb`: ResNet50 fine-tuning, model comparison, validation results, and checkpoint saving.
- `fine_tune.ipynb`: Custom CNN baseline training.

## Notes

- The dataset folder and local virtual environments are not included in this repository.
- The app includes the trained checkpoints required for inference.
- If dependencies change, regenerate the backend environment from `requirements.txt` and the frontend environment from `package.json`.
