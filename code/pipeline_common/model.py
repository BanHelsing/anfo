import random
import sys
import time
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .manifest import ManifestRecord


class ManifestDataset(Dataset):
    """Image dataset backed by an already validated manifest selection."""

    def __init__(
        self,
        data_dir,
        records,
        transform=None,
    ):
        self.data_dir = Path(data_dir)
        self.records = list(records)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.data_dir.joinpath(*PurePosixPath(record.relative_path).parts)
        with Image.open(path) as source_image:
            image = source_image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(record.label / 100.0, dtype=torch.float32)
        return image, label


def make_transforms(training):
    operations = [transforms.Resize((224, 224))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transforms.Compose(operations)


def create_model(pretrained, freeze_for_training):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_for_training:
        for parameter in model.parameters():
            parameter.requires_grad = False

    input_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(input_features, 1),
        nn.Sigmoid(),
    )

    if freeze_for_training:
        for parameter in model.features[-1].parameters():
            parameter.requires_grad = True
    return model


def cpu_state_dict(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def load_state_dict_safely(path):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Checkpoint is not a non-empty state dictionary: {path}")
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state.items()):
        raise ValueError(f"Checkpoint contains values other than model tensors: {path}")
    return state


def select_device(requested):
    if requested not in {"auto", "mps", "dml", "cpu"}:
        raise ValueError("Device must be one of: auto, mps, dml, cpu")

    if requested in {"auto", "mps"}:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps"), "mps"
        if requested == "mps":
            if mps_backend is None or not mps_backend.is_built():
                raise RuntimeError(
                    "MPS was requested but this PyTorch installation was built "
                    "without MPS support."
                )
            raise RuntimeError(
                "MPS was requested but is unavailable on this macOS system."
            )

    if requested in {"auto", "dml"}:
        try:
            import torch_directml

            return torch_directml.device(), "dml"
        except (ImportError, OSError, RuntimeError) as error:
            if requested == "dml":
                raise RuntimeError("DirectML was requested but is unavailable.") from error
    return torch.device("cpu"), "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_data_loader(
    dataset,
    batch_size,
    shuffle,
    seed,
    num_workers,
):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def resolve_num_workers(requested, leave_out_level, device_name):
    if requested is not None:
        return requested
    if leave_out_level is not None and sys.platform == "darwin" and device_name == "mps":
        return 0
    return 4


def predict(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            output = model(images.to(device)).squeeze(dim=1).cpu()
            predictions.extend((output * 100.0).tolist())
            targets.extend((labels * 100.0).tolist())
    if not predictions:
        raise ValueError("Cannot evaluate an empty data loader.")
    return predictions, targets


def benchmark_inference(model, images, device, iterations=20):
    if iterations <= 0:
        raise ValueError("Iterations must be greater than zero.")
    images = images.to(device)
    model.eval()

    def synchronize():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(3):
            model(images)
        synchronize()
        started_at = time.perf_counter()
        for _ in range(iterations):
            model(images)
        synchronize()

    elapsed = time.perf_counter() - started_at
    return {
        "seconds_per_batch": elapsed / iterations,
        "images_per_second": images.shape[0] * iterations / elapsed,
    }
