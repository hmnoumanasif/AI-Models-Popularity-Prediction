"""Shared PyTorch device selection."""
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def device_report() -> dict:
    report = {"device": str(device), "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["cuda_version"] = torch.version.cuda
    else:
        report["gpu_name"] = None
        report["cuda_version"] = None
    return report
