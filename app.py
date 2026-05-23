"""
Alzheimer MRI Classifier — Flask backend
Modelos: ResNet-2D (slices) y ResNet-3D (volumen completo)
"""

import os
import io
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from scipy.ndimage import zoom
import nibabel as nib
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_EXTENSIONS = {".nii", ".gz", ".npy", ".hdr", ".img"}

# ── Rutas a los checkpoints (ajusta según tu estructura en Drive/disco) ──────
# Copia los .pth a la carpeta models/ junto a app.py
MODEL_2D_PATH = os.path.join("models", "best_dcgan_aug_resnet18.pth")   # ejemplo
MODEL_3D_PATH = os.path.join("models", "resnet18_dcgan_aug_best.pth")   # ejemplo

TARGET_SHAPE_3D = (64, 64, 64)


# ─────────────────────────────────────────────────────────────────
#  Arquitecturas
# ─────────────────────────────────────────────────────────────────

def build_resnet2d(model_name="resnet18"):
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
    else:
        model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet3D(nn.Module):
    def __init__(self, layers, num_classes=1):
        super().__init__()
        self.in_planes = 64
        self.stem = nn.Sequential(
            nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d(3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64,  layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride):
        layers = [BasicBlock3D(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.pool(x).flatten(1))


def build_resnet3d(model_name="resnet18"):
    cfg = {"resnet18": [2, 2, 2, 2], "resnet34": [3, 4, 6, 3]}
    return ResNet3D(cfg[model_name])


# ─────────────────────────────────────────────────────────────────
#  Carga de modelos
# ─────────────────────────────────────────────────────────────────

_models_cache = {}


def load_model_2d(path=MODEL_2D_PATH):
    if "2d" in _models_cache:
        return _models_cache["2d"]
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model_name = ckpt.get("model_name", "resnet18")
    model = build_resnet2d(model_name).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _models_cache["2d"] = (model, ckpt)
    return _models_cache["2d"]


def load_model_3d(path=MODEL_3D_PATH):
    if "3d" in _models_cache:
        return _models_cache["3d"]
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model_name = ckpt.get("model_name", "resnet18")
    model = build_resnet3d(model_name).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _models_cache["3d"] = (model, ckpt)
    return _models_cache["3d"]


# ─────────────────────────────────────────────────────────────────
#  Preprocesamiento
# ─────────────────────────────────────────────────────────────────

def load_volume(file_bytes, filename):
    """Carga un volumen MRI desde bytes. Soporta .nii/.nii.gz y .npy"""
    fname = filename.lower()
    if fname.endswith(".npy"):
        vol = np.load(io.BytesIO(file_bytes)).astype(np.float32)
    elif fname.endswith(".nii") or fname.endswith(".nii.gz"):
        # nibabel necesita un archivo temporal
        import tempfile
        suffix = ".nii.gz" if fname.endswith(".nii.gz") else ".nii"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(file_bytes)
            tmp_path = f.name
        img = nib.load(tmp_path)
        vol = np.squeeze(img.get_fdata()).astype(np.float32)
        os.unlink(tmp_path)
    else:
        raise ValueError(f"Formato no soportado: {filename}")
    return np.squeeze(vol)


def preprocess_3d(vol):
    mask = vol > 0
    if mask.sum() > 0:
        vol = (vol - vol[mask].mean()) / (vol[mask].std() + 1e-8)
    factors = [t / s for t, s in zip(TARGET_SHAPE_3D, vol.shape)]
    vol = zoom(vol, factors, order=1)
    tensor = torch.tensor(vol[np.newaxis, np.newaxis], dtype=torch.float32)
    return tensor


def preprocess_2d(vol):
    """Extrae slices axiales centrales (como el modelo 2D espera)."""
    from torchvision import transforms
    D = vol.shape[2] if vol.ndim == 3 else vol.shape[0]
    # Tomar slice central
    mid = D // 2
    slices_idx = [max(0, mid - 10), mid, min(D - 1, mid + 10)]

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    tensors = []
    for idx in slices_idx:
        if vol.ndim == 3:
            sl = vol[:, :, idx]
        else:
            sl = vol[idx]
        # Normalizar a uint8
        sl = sl - sl.min()
        if sl.max() > 0:
            sl = (sl / sl.max() * 255).astype(np.uint8)
        else:
            sl = sl.astype(np.uint8)
        # Convertir a RGB (3 canales)
        sl_rgb = np.stack([sl] * 3, axis=-1)
        tensors.append(transform(sl_rgb))
    return torch.stack(tensors)  # (N_slices, 3, 128, 128)


# ─────────────────────────────────────────────────────────────────
#  Rutas Flask
# ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    return jsonify({
        "model_2d_loaded": os.path.exists(MODEL_2D_PATH),
        "model_3d_loaded": os.path.exists(MODEL_3D_PATH),
        "device": str(DEVICE),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No se recibió archivo"}), 400

    file = request.files["file"]
    model_type = request.form.get("model", "3d").lower()
    filename = secure_filename(file.filename)
    file_bytes = file.read()

    try:
        vol = load_volume(file_bytes, filename)
    except Exception as e:
        return jsonify({"error": f"Error al cargar el volumen: {str(e)}"}), 400

    try:
        if model_type == "3d":
            result = _predict_3d(vol)
        else:
            result = _predict_2d(vol)
    except Exception as e:
        return jsonify({"error": f"Error en inferencia: {str(e)}"}), 500

    return jsonify(result)


def _predict_3d(vol):
    entry = load_model_3d()
    if entry is None:
        return {"error": "Modelo 3D no disponible. Copia el .pth a models/"}
    model, ckpt = entry
    threshold = ckpt.get("optimal_threshold", 0.5)
    tensor = preprocess_3d(vol).to(DEVICE)
    with torch.no_grad():
        logit = model(tensor).squeeze()
        prob = torch.sigmoid(logit).item()
    label = "Very Mild Dementia" if prob >= threshold else "Non-Demented"
    return {
        "model": "3D ResNet",
        "prob_vmd": round(prob, 4),
        "prob_nd": round(1 - prob, 4),
        "label": label,
        "threshold": round(threshold, 3),
        "volume_shape": list(vol.shape),
    }


def _predict_2d(vol):
    entry = load_model_2d()
    if entry is None:
        return {"error": "Modelo 2D no disponible. Copia el .pth a models/"}
    model, ckpt = entry
    threshold = ckpt.get("optimal_threshold", 0.5)
    slices = preprocess_2d(vol).to(DEVICE)
    with torch.no_grad():
        logits = model(slices).squeeze()
        probs = torch.sigmoid(logits)
    prob = probs.mean().item()
    label = "Very Mild Dementia" if prob >= threshold else "Non-Demented"
    return {
        "model": "2D ResNet (slice-aggregation)",
        "prob_vmd": round(prob, 4),
        "prob_nd": round(1 - prob, 4),
        "label": label,
        "threshold": round(threshold, 3),
        "volume_shape": list(vol.shape),
        "slices_used": int(slices.shape[0]),
    }


if __name__ == "__main__":
    app.run(debug=True, port=5000)
