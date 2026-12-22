"""NeuraScan Flask + ViT-B/16. Educational/demo only — not a medical diagnosis."""
import base64, io, logging, os
import torch, torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torch import nn
from torchvision import models, transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_INFO = {c: {"color": col, "description": desc} for c, col, desc in [
    ("glioma", "#FF4757", "Tumor originating in glial cells."),
    ("meningioma", "#FFA502", "Tumor arising from the meninges."),
    ("notumor", "#2ED573", "No tumor class predicted by the model."),
    ("pituitary", "#1E90FF", "Tumor in the pituitary gland.")]}
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

def build_model():
    m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
    m.heads = nn.Linear(in_features=768, out_features=len(CLASS_NAMES))
    return m.to(DEVICE)

MODEL_PATH = os.getenv("MODEL_PATH", "model.pth")
DEMO_MODE = not os.path.exists(MODEL_PATH)
model = build_model()
if DEMO_MODE:
    log.warning("model.pth not found at %s — DEMO MODE / UNTRAINED WEIGHTS. Predictions are NOT valid.", MODEL_PATH)
else:
    try:
        # Safe loading: expect a state_dict saved with torch.save(model.state_dict(), "model.pth")
        state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        log.info("Loaded trained state_dict from %s", MODEL_PATH)
    except Exception as e:
        DEMO_MODE = True
        log.error("Could not safely load %s (%s). Falling back to DEMO MODE. "
                  "Re-save weights as a state_dict; do not use weights_only=False with untrusted files.", MODEL_PATH, e)
model.eval()
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

@app.route("/")
def index():
    return render_template("index.html", demo_mode=DEMO_MODE)

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if os.path.splitext(file.filename)[1].lower() not in ALLOWED_EXT:
        return jsonify({"error": "Only JPG/PNG images are allowed"}), 400
    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            probs = F.softmax(model(tensor), dim=1)[0]
        results = sorted(({"class": c, "probability": round(float(probs[i]) * 100, 2),
                           "color": CLASS_INFO[c]["color"]} for i, c in enumerate(CLASS_NAMES)),
                         key=lambda d: d["probability"], reverse=True)
        top = results[0]
        return jsonify({"prediction": top["class"], "confidence": top["probability"],
                        "description": CLASS_INFO[top["class"]]["description"],
                        "all_probs": results, "demo_mode": DEMO_MODE,
                        "disclaimer": "For educational/demo purposes only — not a medical diagnosis.",
                        "image": "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode()})
    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File too large. Maximum size is 10MB."}), 413

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
