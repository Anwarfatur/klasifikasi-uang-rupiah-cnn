import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

from src.config import CLASS_TO_IDX, CLEAN_DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def resolve_clean_image_path(row) -> Path:
    """Resolve dataset image path portably even when the project folder is moved."""
    raw = Path(str(row["clean_path"]))
    if raw.exists():
        return raw
    return CLEAN_DATA_DIR / str(row["class_name"]) / str(row["clean_filename"])


def apply_clahe_rgb(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local luminance contrast in LAB space without shifting chromaticity."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


class RandomRightAngleRotation:
    """Rotate by 90/180/270 degrees to handle arbitrary smartphone camera orientations."""

    def __init__(self, p: float = 0.45):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            angle = random.choice((90, 180, 270))
            return img.rotate(angle, expand=False)
        return img


class RandomWhiteBalanceTint:
    """Perturb per-channel RGB gain to eliminate camera white-balance/tint shortcuts."""

    def __init__(self, gain_range: tuple[float, float] = (0.78, 1.24), p: float = 0.75):
        self.gain_range = gain_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        arr = np.array(img, dtype=np.float32)
        gains = np.array(
            [random.uniform(*self.gain_range) for _ in range(3)],
            dtype=np.float32,
        )
        tinted = np.clip(arr * gains[None, None, :], 0, 255).astype(np.uint8)
        return Image.fromarray(tinted)


class RandomFramedMargin:
    """Occasionally embed banknote crop inside a neutral margin to handle wider framing."""

    def __init__(self, scale_range: tuple[float, float] = (0.70, 0.90), p: float = 0.25):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        scale = random.uniform(*self.scale_range)
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        bg_val = random.randint(35, 240)
        bg_jitter = [max(0, min(255, bg_val + random.randint(-12, 12))) for _ in range(3)]
        canvas = Image.new("RGB", (w, h), tuple(bg_jitter))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        off_x = random.randint(0, w - nw)
        off_y = random.randint(0, h - nh)
        canvas.paste(resized, (off_x, off_y))
        return canvas


class RandomBlurOrNoise:
    """Apply mild blur or sensor noise so models rely on watermark structure, not sharpness."""

    def __init__(self, p: float = 0.25):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        if random.random() < 0.5:
            radius = random.uniform(0.4, 1.4)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        arr = np.array(img, dtype=np.float32)
        std = random.uniform(4.0, 14.0)
        noise = np.random.normal(0.0, std, arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def get_tensor_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_train_pil_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            RandomRightAngleRotation(p=0.45),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=18),
            transforms.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.72, 1.0),
                ratio=(0.82, 1.22),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            RandomFramedMargin(scale_range=(0.70, 0.90), p=0.25),
            transforms.RandomPerspective(distortion_scale=0.10, p=0.20),
            RandomWhiteBalanceTint(gain_range=(0.78, 1.24), p=0.75),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.45, hue=0.05),
            transforms.RandomGrayscale(p=0.15),
            RandomBlurOrNoise(p=0.25),
        ]
    )


def get_transforms(is_train: bool, img_size: int = IMG_SIZE) -> transforms.Compose:
    if is_train:
        return transforms.Compose([get_train_pil_transforms(img_size=img_size), get_tensor_transform()])
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.LANCZOS),
            get_tensor_transform(),
        ]
    )


def prepare_eval_rgb(
    pil_img: Image.Image,
    use_clahe: bool = False,
    img_size: int = IMG_SIZE,
) -> np.ndarray:
    """Canonical deterministic preprocessing shared identically by evaluation and Streamlit inference."""
    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = rgb_img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    np_rgb = np.array(resized)
    if use_clahe:
        np_rgb = apply_clahe_rgb(np_rgb)
    return np_rgb


def preprocess_pil_image(
    pil_img: Image.Image,
    use_clahe: bool = False,
    img_size: int = IMG_SIZE,
) -> tuple[torch.Tensor, np.ndarray]:
    np_rgb = prepare_eval_rgb(pil_img, use_clahe=use_clahe, img_size=img_size)
    tensor = get_tensor_transform()(Image.fromarray(np_rgb)).unsqueeze(0)
    return tensor, np_rgb


class RupiahWatermarkDataset(Dataset):
    def __init__(self, dataframe, use_clahe: bool = False, is_train: bool = False, img_size: int = IMG_SIZE):
        self.df = dataframe.reset_index(drop=True)
        self.use_clahe = use_clahe
        self.is_train = is_train
        self.img_size = img_size
        self.train_pil_tf = get_train_pil_transforms(img_size=img_size) if is_train else None
        self.tensor_tf = get_tensor_transform()
        self.labels = [CLASS_TO_IDX[c] for c in self.df["class_name"].tolist()]

        cache_dim = max(img_size + 64, 288)
        self._images: list[Image.Image] = []

        for _, row in self.df.iterrows():
            img_path = resolve_clean_image_path(row)
            with Image.open(img_path) as img:
                if self.is_train:
                    rgb_img = ImageOps.exif_transpose(img).convert("RGB")
                    rgb_img = rgb_img.resize((cache_dim, cache_dim), Image.Resampling.LANCZOS)
                    self._images.append(rgb_img)
                else:
                    # Use the exact same canonical preprocessing as Streamlit inference (zero train/eval skew).
                    np_rgb = prepare_eval_rgb(img, use_clahe=self.use_clahe, img_size=self.img_size)
                    self._images.append(Image.fromarray(np_rgb))

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int):
        img = self._images[idx]
        if self.is_train:
            img = self.train_pil_tf(img)
            if self.use_clahe:
                img = Image.fromarray(apply_clahe_rgb(np.array(img)))
        tensor = self.tensor_tf(img)
        return tensor, self.labels[idx]


def make_balanced_sampler(labels: list[int], num_samples: int | None = None) -> WeightedRandomSampler:
    counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(counts, 1)
    sample_weights = [float(class_weights[y]) for y in labels]
    total_draws = num_samples if num_samples is not None else max(len(labels), 192)
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=total_draws,
        replacement=True,
    )
