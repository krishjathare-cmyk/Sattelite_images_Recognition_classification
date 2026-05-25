import { useState } from "react";
import "./App.css";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [modelResults, setModelResults] = useState([]);
  const [loading, setLoading] = useState(false);

  function formatModelName(modelName) {
    return modelName.replace("_", " ").toUpperCase();
  }

  function handleImageChange(event) {
    const file = event.target.files[0];

    if (file) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setModelResults([]);
    }
  }

  async function handlePredict() {
    if (!image) {
      alert("Please upload an image first");
      return;
    }

    const formData = new FormData();
    formData.append("image", image);

    setLoading(true);
    setResult(null);
    setModelResults([]);

    try {
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (data.error) {
        setResult({
          prediction: data.error,
          confidence: 0,
        });
      } else {
        const readings = Object.entries(data).map(([modelName, reading]) => ({
          modelName,
          modelLabel: formatModelName(modelName),
          prediction: reading.prediction,
          probability: reading.probability,
        })).sort((a, b) => b.probability - a.probability);
        const bestReading = readings.reduce(
          (best, reading) =>
            reading.probability > best.probability ? reading : best,
          readings[0]
        );

        setModelResults(readings);
        setResult({
          modelName: bestReading.modelName,
          modelLabel: bestReading.modelLabel,
          prediction: bestReading.prediction,
          confidence: bestReading.probability,
        });
      }
    } catch (error) {
      console.error("Error:", error);

      setResult({
        prediction: "Error connecting to Flask API",
        confidence: 0,
      });
      setModelResults([]);
    }

    setLoading(false);
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="material-icons">satellite_alt</span>
          <h1>Intelligent Vision</h1>
        </div>

        <div className="profile-circle">AI</div>
      </header>

      <main className="main">
        <section className="hero-card">
          <div className="hero-left">
            <p className="label">EUROSAT IMAGE CLASSIFICATION</p>
            <h2>Satellite Land-Cover Prediction</h2>
            <p className="description">
              Upload a satellite image and classify it using your PyTorch model
              running through a Flask API.
            </p>

            <div className="upload-box">
              <input
                id="imageUpload"
                type="file"
                accept="image/*"
                onChange={handleImageChange}
              />

              <label htmlFor="imageUpload" className="upload-label">
                <span className="material-icons">cloud_upload</span>
                Choose Satellite Image
              </label>
            </div>

            <button
              className="scan-button"
              onClick={handlePredict}
              disabled={loading}
            >
              <span className="material-icons">
                {loading ? "sync" : "center_focus_strong"}
              </span>
              {loading ? "Analyzing..." : "Run Prediction"}
            </button>
          </div>

          <div className="hero-right">
            <div className="radar-bg">
              <div className="circle circle-1"></div>
              <div className="circle circle-2"></div>
              <div className="circle circle-3"></div>
            </div>

            <div className="preview-card">
              {preview ? (
                <>
                  <img src={preview} alt="Uploaded satellite preview" />
                  {loading && <div className="scan-line"></div>}
                </>
              ) : (
                <div className="empty-preview">
                  <span className="material-icons">image_search</span>
                  <p>No image uploaded</p>
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="status-grid">
          <div className="status-card">
            <div className="card-header">
              <p>AI ENGINE STATUS</p>
              <span className="online-dot">ONLINE</span>
            </div>

            <h3>1</h3>
            <p className="muted">Active PyTorch model ready</p>

            <div className="tags">
              <span>ResNet</span>
              <span>EuroSAT</span>
              <span>Flask API</span>
            </div>
          </div>

          <div className="status-card">
            <div className="card-header">
              <p>REQUEST TYPE</p>
              <span className="online-dot">POST</span>
            </div>

            <h3>Image</h3>
            <p className="muted">React sends image using FormData</p>

            <div className="code-pill">/predict</div>
          </div>
        </section>

        {result && (
          <section className="result-section">
            <div className="result-main">
              <p className="label">HIGHEST PROBABILITY</p>
              {result.modelLabel && (
                <span className="winner-pill">{result.modelLabel}</span>
              )}
              <h2>{result.prediction}</h2>
            </div>

            <div className="confidence-card">
              <p>Confidence</p>
              <h3>
                {typeof result.confidence === "number"
                  ? `${(result.confidence * 100).toFixed(2)}%`
                  : result.confidence}
              </h3>
            </div>
          </section>
        )}

        {modelResults.length > 0 && (
          <section className="readings-section">
            <p className="label">MODEL READINGS</p>
            <div className="readings-grid">
              {modelResults.map((reading) => (
                <div className="reading-card" key={reading.modelName}>
                  <p className="reading-model">{reading.modelLabel}</p>

                  <div className="reading-row">
                    <span>Result</span>
                    <h3>{reading.prediction}</h3>
                  </div>

                  <div className="reading-row">
                    <span>Probability</span>
                    <strong>{(reading.probability * 100).toFixed(2)}%</strong>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        <section className="model-grid">
          <InfoCard
            icon="terrain"
            tag="PROJECT"
            title="About Project"
            subtitle="EuroSAT satellite land-cover classifier for 10 scene categories."
            items={[
              "PyTorch training pipeline",
              "Image upload through React",
              "Flask API for inference",
            ]}
          />

          <InfoCard
            icon="memory"
            tag="MODELS"
            title="Models Trained"
            subtitle="Five model variants were tested for satellite image classification."
            items={[
              "V1: ResNet50 + linear head",
              "V2: ResNet50 + MLP dropout head",
              "V3: ResNet50 without layer4 + MLP",
              "V4: ResNet50 without layer4 + deeper MLP",
              "V5: Custom CNN baseline",
            ]}
          />

          <InfoCard
            icon="analytics"
            tag="VALIDATION"
            title="Validation Accuracy"
            subtitle="Best ResNet validation accuracy: 98.50%. Average across all five models: 95.82%."
            items={[
              "V1: 98.50%",
              "V2: 98.24%",
              "V3: 97.72%",
              "V4: 97.80%",
              "V5: 86.83%",
            ]}
          />
        </section>
      </main>
    </div>
  );
}

function InfoCard({ icon, tag, title, subtitle, items }) {
  return (
    <div className="model-card">
      <div className="model-top">
        <span className="material-icons">{icon}</span>
        <span className="model-id">{tag}</span>
      </div>

      <h3>{title}</h3>
      <p>{subtitle}</p>

      <ul className="info-list">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export default App;
