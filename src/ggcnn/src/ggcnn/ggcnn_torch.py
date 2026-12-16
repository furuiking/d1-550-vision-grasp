import os
from os import path

import numpy as np
import scipy.ndimage as ndimage

TORCH_IMPORT_ERROR = None
try:
    import torch
except Exception as exc:
    torch = None
    TORCH_IMPORT_ERROR = exc

from ggcnn.depth import process_depth_image

MODEL_FILE = os.environ.get("GGCNN_MODEL_FILE", "")

if torch is not None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from torch import nn
else:
    device = None

    class nn:  # minimal placeholder for import-time compatibility
        Module = object

class GGCNN2(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=11, padding=5),   # 0
            nn.ReLU(),                                       # 1
            nn.Conv2d(16, 16, kernel_size=5, padding=2),   # 2
            nn.ReLU(),                                       # 3
            nn.MaxPool2d(2, 2),                              # 4
            nn.Conv2d(16, 16, kernel_size=5, padding=2),   # 5
            nn.ReLU(),                                       # 6
            nn.Conv2d(16, 16, kernel_size=5, padding=2),   # 7
            nn.ReLU(),                                       # 8
            nn.MaxPool2d(2, 2),                              # 9 (placeholder)
            nn.Conv2d(16, 32, kernel_size=5, padding=2),   # 10
            nn.ReLU(),                                       # 11
            nn.Conv2d(32, 32, kernel_size=5, padding=2),   # 12
            nn.ReLU(),                                       # 13
            nn.UpsamplingBilinear2d(scale_factor=2),        # 14
            nn.Conv2d(32, 16, kernel_size=3, padding=1),   # 15
            nn.ReLU(),                                       # 16
            nn.UpsamplingBilinear2d(scale_factor=2),        # 17
            nn.Conv2d(16, 16, kernel_size=3, padding=1),   # 18
            nn.ReLU(),                                       # 19
        )
        self.pos_output = nn.Conv2d(16, 1, kernel_size=1)
        self.cos_output = nn.Conv2d(16, 1, kernel_size=1)
        self.sin_output = nn.Conv2d(16, 1, kernel_size=1)
        self.width_output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        x = self.features(x)
        return (torch.sigmoid(self.pos_output(x)),
                torch.tanh(self.cos_output(x)),
                torch.tanh(self.sin_output(x)),
                torch.sigmoid(self.width_output(x)))

model = None
MODEL_ERROR = None
if torch is None:
    MODEL_ERROR = f"PyTorch import failed: {TORCH_IMPORT_ERROR}"
elif not path.isfile(MODEL_FILE):
    MODEL_ERROR = f"Set GGCNN_MODEL_FILE to the GG-CNN2 state_dict file (got {MODEL_FILE!r})"
else:
    try:
        candidate = GGCNN2()
        candidate.load_state_dict(torch.load(MODEL_FILE, map_location="cpu", weights_only=True))
        model = candidate.eval().to(device)
        del candidate
    except Exception as exc:
        MODEL_ERROR = f"Error loading model from {MODEL_FILE}: {exc}"


def model_status():
    if MODEL_ERROR is None:
        return f"ready ({device})"
    return MODEL_ERROR


def predict(depth, process_depth=True, crop_size=300, out_size=300, depth_nan_mask=None, crop_y_offset=0, filters=(2.0, 1.0, 1.0)):
    if model is None:
        raise RuntimeError(model_status())

    if process_depth:
        depth, depth_nan_mask = process_depth_image(depth, crop_size, out_size=out_size, return_mask=True, crop_y_offset=crop_y_offset)

    depth = np.clip((depth - depth.mean()), -1, 1)
    depthT = torch.from_numpy(depth.reshape(1, 1, out_size, out_size).astype(np.float32)).to(device)
    with torch.no_grad():
        pred_out = model(depthT)

    points_out = pred_out[0].cpu().numpy().squeeze()
    mask = None
    if depth_nan_mask is not None:
        mask = np.asarray(depth_nan_mask, dtype=bool)
        if mask.shape != points_out.shape:
            raise ValueError("depth mask shape differs from model output")
        points_out[mask] = 0

    cos_out = pred_out[1].cpu().numpy().squeeze()
    sin_out = pred_out[2].cpu().numpy().squeeze()
    ang_out = np.arctan2(sin_out, cos_out) / 2.0

    width_out = pred_out[3].cpu().numpy().squeeze() * 150.0

    if filters[0]:
        points_out = ndimage.gaussian_filter(points_out, filters[0])
    if filters[1]:
        ang_out = ndimage.gaussian_filter(ang_out, filters[1])
    if filters[2]:
        width_out = ndimage.gaussian_filter(width_out, filters[2])

    points_out = np.clip(points_out, 0.0, 1.0-1e-3)

    if mask is not None:
        points_out[mask] = 0
    return points_out, ang_out, width_out, depth.squeeze()
