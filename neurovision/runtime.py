from pathlib import Path

import torch

from .network import Network

ROOT = Path(__file__).resolve().parents[1]


def load_model(root: Path = ROOT) -> Network:
    torch.set_num_threads(2)
    model = Network()
    model.load_state_dict(torch.load(root / "digits.pt", map_location="cpu", weights_only=True))
    if torch.cuda.is_available():
        try:
            model.cuda()
            with torch.inference_mode():
                model(torch.zeros(32, 1, 8, 8, device="cuda"))
        except torch.cuda.OutOfMemoryError:
            model.cpu()
            torch.cuda.empty_cache()
    return model.eval()


def system_info(model: Network) -> dict:
    available = torch.cuda.is_available()
    return dict(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                device=str(next(model.parameters()).device),
                gpu=torch.cuda.get_device_name() if available else None,
                vram_bytes=torch.cuda.get_device_properties(0).total_memory if available else None)
