"""
Oral Cancer Screening Tool — Hugging Face Spaces Deployment
Model: EfficientNet-B4 (timm) fine-tuned with Focal Loss
Threshold: 0.30 (calibrated for F1-optimal)
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import gradio as gr

# ─────────────────────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────────────────────
IMG_SIZE       = 224        # must match training transforms
BEST_THRESHOLD = 0.30       # calibrated F1-optimal threshold from training
CLASSES        = ["non_cancer", "cancer"]   # 0 = non_cancer, 1 = cancer
CANCER_IDX     = 1          # index of the "cancer" class
DEVICE         = torch.device("cpu")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pth")
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample")

# ─────────────────────────────────────────────────────────
# 2. MODEL ARCHITECTURE  (must exactly match training)
#    Custom head: Dropout → Linear(256) → ReLU → Dropout → Linear(2)
# ─────────────────────────────────────────────────────────
class OralCancerModel(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=False,
            num_classes=0,          # remove head
        )
        feat_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


# ─────────────────────────────────────────────────────────
# 3. LOAD WEIGHTS
# ─────────────────────────────────────────────────────────
def load_model() -> OralCancerModel:
    model = OralCancerModel(num_classes=2)
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  WARNING: Model weights not found at: {MODEL_PATH}")
        print("   Running with UNTRAINED weights — predictions will be random.")
        model.to(DEVICE)
        model.eval()
        return model
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    # Unwrap common checkpoint formats
    if isinstance(state_dict, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state_dict:
                state_dict = state_dict[key]
                break
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    print("✅ Model loaded successfully from", MODEL_PATH)
    return model


model = load_model()

# ─────────────────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────────────────
val_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225],
    ),
])


# ─────────────────────────────────────────────────────────
# 5. GRAD-CAM
# ─────────────────────────────────────────────────────────
class GradCAM:
    """
    Grad-CAM for a target layer.
    Uses register_forward_hook / register_full_backward_hook so that
    it works on CPU (no .cuda() calls).
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int]:
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


# Hook to the last conv layer of EfficientNet-B4
gradcam = GradCAM(model, model.backbone.conv_head)


# ─────────────────────────────────────────────────────────
# 6. INFERENCE PIPELINE
# ─────────────────────────────────────────────────────────
def predict_image(pil_image: Image.Image) -> tuple[str, float, np.ndarray]:
    """
    Returns
    -------
    prediction  : 'cancer' or 'non_cancer'
    cancer_prob : float probability of cancer class
    overlay     : numpy HWC uint8 array (Grad-CAM heatmap blended onto original)
    """
    pil_image = pil_image.convert("RGB")
    tensor = val_tfm(pil_image).unsqueeze(0).to(DEVICE)

    # Grad-CAM (needs grad)
    cam, _ = gradcam.generate(tensor, class_idx=CANCER_IDX)

    # Probability (no grad needed)
    with torch.no_grad():
        cancer_prob = F.softmax(model(tensor), dim=1)[0, CANCER_IDX].item()

    prediction = "cancer" if cancer_prob >= BEST_THRESHOLD else "non_cancer"

    # Build overlay — use raw resized pixels (same as notebook)
    orig_np = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.55 * orig_np + 0.45 * heatmap, 0, 1)
    overlay = (overlay * 255).astype(np.uint8)

    return prediction, cancer_prob, overlay


# ─────────────────────────────────────────────────────────
# 7. GRADIO CALLBACK
# ─────────────────────────────────────────────────────────
def gradio_predict(image: Image.Image | None):
    if image is None:
        return None, "⚠️  Please upload an image or capture from webcam."

    pred, cancer_prob, overlay = predict_image(image)

    if cancer_prob >= 0.70:
        risk_level = "HIGH"
    elif cancer_prob >= BEST_THRESHOLD:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    icon    = "⚠️ WARNING" if pred == "cancer" else "✅ CLEAR"
    verdict = (
        f"{icon}\n"
        f"Result            : {'POTENTIAL MALIGNANCY DETECTED' if pred == 'cancer' else 'NO MALIGNANCY DETECTED'}\n"
        f"Cancer probability: {cancer_prob:.1%}\n"
        f"Decision threshold: {BEST_THRESHOLD:.2f}  (calibrated F1-optimal)\n"
        f"Risk level        : {risk_level}\n\n"
        f"⚠️ This is a research screening tool only.\n"
        f"   Always consult a qualified medical professional."
    )

    return overlay, verdict


# ─────────────────────────────────────────────────────────
# 8. SAMPLE IMAGES
# ─────────────────────────────────────────────────────────
def _get_examples():
    """Return list of sample image paths for Gradio Examples widget."""
    if not os.path.isdir(SAMPLE_DIR):
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples = sorted(
        p for p in os.listdir(SAMPLE_DIR)
        if os.path.splitext(p)[1].lower() in exts
    )
    return [[os.path.join(SAMPLE_DIR, s)] for s in samples]


# ─────────────────────────────────────────────────────────
# 9. GRADIO UI
# ─────────────────────────────────────────────────────────
with gr.Blocks(title="Oral Cancer Screening") as demo:
    gr.Markdown("# 🦷 Oral Cancer Screening Tool")
    gr.Markdown(
        "> **Research / educational tool only — not a clinical diagnosis.  "
        "Always consult a qualified medical professional.**"
    )
    gr.Markdown(
        f"**Model:** EfficientNet-B4 · "
        f"**Loss:** Focal Loss · "
        f"**Threshold:** {BEST_THRESHOLD:.2f} (F1-calibrated)"
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(
                type="pil",
                label="Upload oral cavity photo or use webcam",
                sources=["upload", "webcam"],
            )
            submit_btn = gr.Button("Analyse Image", variant="primary")

        with gr.Column(scale=1):
            heatmap_out = gr.Image(label="Grad-CAM Attention Heatmap", type="numpy")
            verdict_out = gr.Textbox(
                label="Prediction Result", lines=8, interactive=False
            )

    submit_btn.click(
        fn=gradio_predict,
        inputs=[img_input],
        outputs=[heatmap_out, verdict_out],
    )

    examples = _get_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[img_input],
            label="Sample Images (click to load)",
        )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
