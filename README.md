# Microplastic Detection System
AI-Based Microscopic Image Analysis for Drinking Water

## Live Demo
Deployed on Hugging Face Spaces

## How to Run Locally
1. Clone this repo
2. Place Minor_project.pt in root folder
3. Run: pip install -r requirements.txt
4. Run: python app.py
5. Open: http://localhost:7860

## Model Performance
- mAP50:      78.6%
- Precision:  76.8%
- Recall:     75.1%
- Classes:    Film, Fibre, Fragment, Microbeads
- Training:   50 epochs, Tesla T4 GPU, 17 mins

## Tech Stack
Python, YOLOv8, PyTorch, OpenCV, Gradio, Roboflow, Google Colab
