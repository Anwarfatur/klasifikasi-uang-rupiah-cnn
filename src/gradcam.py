import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Compute class activation maps using a forward hook and tensor-level gradient hook."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def remove_hooks(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        self.model.eval()
        self.activations = None
        self.gradients = None
        prev_reqs = [p.requires_grad for p in self.target_layer.parameters()]
        for p in self.target_layer.parameters():
            p.requires_grad = True

        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
            if class_idx is None:
                class_idx = int(np.argmax(probs))

            score = logits[0, class_idx]
            score.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
            cam = cam.squeeze().cpu().numpy()
            cam_min, cam_max = float(cam.min()), float(cam.max())
            if cam_max - cam_min > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)
            return cam, class_idx, probs
        finally:
            for p, req in zip(self.target_layer.parameters(), prev_reqs):
                p.requires_grad = req


def overlay_gradcam(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    h, w = rgb_image.shape[:2]
    resized_map = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255 * np.clip(resized_map, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
