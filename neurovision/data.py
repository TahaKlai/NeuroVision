import torch

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42


def split() -> list[torch.Tensor]:
    data = load_digits()
    x = torch.tensor(data.images, dtype=torch.float32)[:, None] / 16
    y = torch.tensor(data.target)
    return train_test_split(x, y, stratify=y, test_size=0.2, random_state=SEED)


def drawing(pixels: object) -> torch.Tensor:
    if not isinstance(pixels, list) or len(pixels) != 8 or any(
        not isinstance(row, list) or len(row) != 8 or
        any(type(v) not in (float, int) or not 0 <= v <= 1 for v in row)
        for row in pixels
    ):
        raise ValueError("Expected an 8 by 8 array of intensities in [0, 1]")
    x = torch.tensor(pixels, dtype=torch.float32)
    if not x.any():
        raise ValueError("Draw a digit first")
    return x[None, None]
