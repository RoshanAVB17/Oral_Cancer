# Oral Cancer Screening Tool

A web-based research and educational tool designed to detect potential malignancy in oral cavity photos. This application uses a state-of-the-art deep learning model to analyze images and provides both a risk assessment and visual interpretability via attention heatmaps.

⚠️ **Disclaimer**: This is a research and educational tool only — not a clinical diagnosis. Always consult a qualified medical professional.

## Features
- **Inference**: Classifies oral cavity images into `cancer` or `non_cancer`.
- **Interpretability**: Generates a Grad-CAM (Gradient-weighted Class Activation Mapping) heatmap overlaying the original image to highlight the regions the model focused on to make its decision.
- **Calibrated Thresholds**: Uses an F1-optimal calibrated decision threshold to balance false positives and false negatives.
- **Web UI**: User-friendly web interface powered by Gradio, allowing image uploads or direct webcam capture.

## Tech Stack
- **Python**: Core programming language.
- **PyTorch**: Deep learning framework used for model inference and gradient calculations.
- **timm (PyTorch Image Models)**: Provides the pre-trained EfficientNet-B4 backbone architecture.
- **Gradio**: Framework used to build the interactive web user interface.
- **OpenCV & Pillow (PIL)**: Used for image processing, resizing, and heatmap overlay generation.
- **NumPy**: Used for numerical operations and array manipulations.

## Project Structure
```text
.
├── app.py                         # Main application script containing the Gradio UI, model loading, Grad-CAM, and inference logic.
├── model.pth                      # Trained PyTorch model weights (state_dict). *Note: Must be present for accurate predictions.*
├── requirements.txt               # Python dependencies required to run the application.
├── sample/                        # Directory containing sample images (e.g., cancerous and healthy examples) for testing.
│   ├── ZungenCa2a.jpg
│   └── images.jpeg
├── oral_cancer_comparison.ipynb   # Original research notebook containing data processing, model training, evaluation, and baseline comparisons.
└── Readme.md                      # This file.
```

## Model Details
- **Architecture**: EfficientNet-B4 (via `timm`) with a custom classification head (`Dropout(0.4) -> Linear(256) -> ReLU -> Dropout(0.3) -> Linear(2)`).
- **Input Size**: `224x224` pixels.
- **Loss Function**: Fine-tuned using Focal Loss to handle class imbalances and focus on hard examples.

## Setup & Deployment
Please refer to `setup.md` for detailed instructions on how to run this project locally or deploy it to Hugging Face Spaces.
