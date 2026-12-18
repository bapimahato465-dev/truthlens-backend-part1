
"""
TruthLens - Image Deepfake Detector
ViT classifier + Grad-CAM heatmap
Lazy loading, thread-safe inference and input validation.
"""

import logging
import threading

import cv2
import numpy as np
import torch

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

from ..config import IMAGE_MODEL_ID


log = logging.getLogger("truthlens.image")


def _find_fake_index(id2label: dict) -> int:
    """Find fake class index using model labels."""

    fake_labels = {
        "fake",
        "generated",
        "ai",
        "deepfake",
        "synthetic",
        "artificial",
        "ai-generated",
    }

    matches = []

    for idx, label in id2label.items():
        normalized = str(label).strip().lower().replace("_", "-")

        if (
            normalized in fake_labels
            or "deepfake" in normalized
            or "synthetic" in normalized
            or "generated" in normalized
        ):
            matches.append(int(idx))

    if len(matches) != 1:
        raise RuntimeError(
            "Unable to identify fake class uniquely. "
            f"Model labels: {id2label}. "
            "Please configure the fake class index manually."
        )

    return matches[0]


class ImageDetector:
    """Thread-safe ViT image deepfake classifier."""

    def __init__(self, model_id: str = IMAGE_MODEL_ID):

        self.model_id = model_id

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _ensure_loaded(self):
        """Load model only when first prediction is requested."""

        if self._loaded:
            return

        with self._load_lock:

            if self._loaded:
                return

            log.info(
                "Loading image model %s on %s",
                self.model_id,
                self.device,
            )

            self.processor = (
                AutoImageProcessor.from_pretrained(
                    self.model_id
                )
            )

            self.model = (
                AutoModelForImageClassification
                .from_pretrained(self.model_id)
                .to(self.device)
                .eval()
            )

            self.fake_idx = _find_fake_index(
                self.model.config.id2label
            )

            num_classes = self.model.config.num_labels

            if num_classes != 2:
                raise RuntimeError(
                    "This detector currently requires "
                    f"a binary classifier. Found {num_classes} classes."
                )

            self._loaded = True

            log.info("Image model loaded successfully.")

    @staticmethod
    def _validate_image(rgb: Image.Image) -> Image.Image:
        """Validate and normalize image."""

        if not isinstance(rgb, Image.Image):
            raise ValueError(
                "Invalid image. Expected a PIL image."
            )

        rgb = rgb.convert("RGB")

        width, height = rgb.size

        if width < 32 or height < 32:
            raise ValueError(
                "Image resolution is too small."
            )

        if width * height > 25_000_000:
            raise ValueError(
                "Image resolution exceeds 25 megapixels."
            )

        return rgb

    def predict(
        self,
        rgb: Image.Image,
        with_heatmap: bool = True,
    ) -> dict:
        """
        Predict whether image is fake or real.

        Returns:
            fake_probability
            real_probability
            heatmap_rgb
            verdict
            model_id
        """

        self._ensure_loaded()

        rgb = self._validate_image(rgb)

        try:

            inputs = self.processor(
                images=rgb,
                return_tensors="pt",
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            vit = getattr(self.model, "vit", None)

            layer = None

            if with_heatmap and vit is not None:

                encoder = getattr(vit, "encoder", None)

                blocks = getattr(
                    encoder,
                    "layer",
                    None,
                )

                if blocks is None:
                    blocks = getattr(
                        vit,
                        "layers",
                        None,
                    )

                if blocks is not None and len(blocks) > 0:

                    last_block = blocks[-1]

                    layer = getattr(
                        last_block,
                        "layernorm_before",
                        None,
                    )

                    if layer is None:
                        layer = getattr(
                            last_block,
                            "layernorm",
                            None,
                        )

            with self._infer_lock:

                if layer is not None:

                    logits, cam = self._forward_with_cam(
                        inputs,
                        layer,
                    )

                else:

                    with torch.no_grad():
                        logits = self.model(**inputs).logits

                    cam = None

            probs = torch.softmax(
                logits.detach().float(),
                dim=-1,
            )[0].cpu().numpy()

            fake_p = float(probs[self.fake_idx])

            real_p = float(1.0 - fake_p)

            overlay = None

            if cam is not None:
                overlay = self._overlay(
                    np.asarray(rgb),
                    cam,
                )

            verdict = (
                "FAKE"
                if fake_p >= 0.5
                else "REAL"
            )

            return {
                "kind": "image",
                "verdict": verdict,
                "fake_probability": round(fake_p, 4),
                "real_probability": round(real_p, 4),
                "confidence": round(
                    max(fake_p, real_p),
                    4,
                ),
                "heatmap_rgb": overlay,
                "model_id": self.model_id,
                "device": self.device,
                "heatmap_available": overlay is not None,
            }

        except ValueError:
            raise

        except Exception as exc:

            log.exception(
                "Image prediction failed."
            )

            raise RuntimeError(
                "Image analysis failed. Please try another image."
            ) from exc

    def _forward_with_cam(self, inputs, layer):
        """
        Generate Grad-CAM for the fake class.

        Highlights model-influential image regions.
        It does not prove image manipulation.
        """

        store = {}

        def forward_hook(_module, _input, output):

            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    "Unsupported Grad-CAM layer output."
                )

            store["act"] = output

            if output.requires_grad:
                output.register_hook(
                    lambda grad: store.__setitem__(
                        "grad",
                        grad,
                    )
                )

        handle = layer.register_forward_hook(
            forward_hook
        )

        try:

            self.model.zero_grad(set_to_none=True)

            with torch.enable_grad():

                logits = self.model(**inputs).logits

                logits[0, self.fake_idx].backward()

        finally:

            handle.remove()

        if "act" not in store or "grad" not in store:
            raise RuntimeError(
                "Grad-CAM activations or gradients unavailable."
            )

        act = store["act"][0].detach()

        grad = store["grad"][0].detach()

        # Handle CLS token for ViT.
        if act.ndim == 2:

            if act.shape[0] > 1:
                act = act[1:]
                grad = grad[1:]

            token_count = act.shape[0]

            grid_h = int(np.sqrt(token_count))
            grid_w = grid_h

            if grid_h * grid_w != token_count:
                raise RuntimeError(
                    "Non-square patch grid requires "
                    "model-specific Grad-CAM handling."
                )

            weights = grad.mean(dim=0)

            cam = torch.relu(
                (act * weights).sum(dim=1)
            )

            cam = cam.reshape(
                grid_h,
                grid_w,
            )

        else:

            raise RuntimeError(
                "Unsupported activation dimensions for Grad-CAM."
            )

        cam = cam.float().cpu().numpy()

        return logits, cam

    @staticmethod
    def _overlay(
        rgb: np.ndarray,
        cam: np.ndarray,
    ) -> np.ndarray:
        """Create RGB Grad-CAM heatmap overlay."""

        if cam is None:
            return None

        h, w = rgb.shape[:2]

        cam = cv2.resize(
            cam,
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )

        cam = np.maximum(cam, 0)

        minimum = float(cam.min())
        maximum = float(cam.max())

        if maximum - minimum < 1e-8:
            normalized = np.zeros_like(
                cam,
                dtype=np.float32,
            )
        else:
            normalized = (
                cam - minimum
            ) / (
                maximum - minimum
            )

        heat = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
        )

        heat = cv2.cvtColor(
            heat,
            cv2.COLOR_BGR2RGB,
        )

        overlay = (
            0.55 * rgb.astype(np.float32)
            + 0.45 * heat.astype(np.float32)
        )

        return np.clip(
            overlay,
            0,
            255,
        ).astype(np.uint8)


# Global detector instance.

_detector = None

_detector_lock = threading.Lock()


def get_image_detector() -> ImageDetector:
    """Return shared image detector instance."""

    global _detector

    with _detector_lock:

        if _detector is None:

            _detector = ImageDetector()

        return _detector
