# NeuraScan — Brain Tumor Detection (Flask + ViT-B/16)

## Overview
Web app that classifies an uploaded MRI image into glioma, meningioma, no tumor, or pituitary using a Vision Transformer (ViT-B/16) served by Flask. For educational/demo purposes only — not a medical diagnosis.

Portfolio: https://jayakumar-ai.netlify.app  
GitHub: https://github.com/36gd/neurascan-vit-brain-tumor  
GitHub Pages simulation: https://36gd.github.io/neurascan-vit-brain-tumor/

> GitHub Pages hosts only static HTML/JS simulations. It does not run Python/Flask/FastAPI/PostgreSQL servers.

## Architecture
```mermaid
flowchart LR
 Upload[JPG/PNG upload] --> Flask --> Preprocess[Resize 224 + Normalize] --> ViT[ViT-B/16 PyTorch] --> Softmax --> UI[4-class probabilities]
```

## Tech Stack
- Python, Flask, PyTorch, Torchvision ViT-B/16, Pillow, HTML/CSS/JS

## Setup / Run
```bash
python -m venv .venv
pip install -r requirements.txt
# Place trained weights as model.pth (state_dict) in this folder, or set MODEL_PATH
python app.py
# Open http://127.0.0.1:5000
```

## Current Status / Limitations
- **Demo Mode / Untrained Weights** banner appears when `model.pth` is missing; predictions are then not valid.
- Trained `model.pth` was not in the uploaded ZIP and is gitignored; add it locally.
- No accuracy/F1 metrics are claimed; none were in the uploaded files.
- Safe `weights_only=True` state_dict loading; JPG/PNG and 10MB validation; debug=False.

## Demo Recording
<!-- TODO: Add a 30-second GIF/video of real execution here. Do not replace it with simulated footage labelled as real. -->
_Placeholder: 30-second GIF/video of real execution to be added._

## Author
Jayakumar E. — https://github.com/36gd — https://jayakumar-ai.netlify.app
