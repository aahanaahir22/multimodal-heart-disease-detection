"""Dependency and checkpoint checks for the research demo."""
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ("torch", "torchvision", "numpy", "PIL", "albumentations", "cv2", "nibabel", "scipy")
CHECKPOINTS = (
    "outputs/checkpoints/densenet121_best.pt",
    "outputs/checkpoints/echo/echo_cnn_lstm_best.pt",
    "outputs/checkpoints/mri/mri_resnet18_bilstm_best.pt",
    "outputs/checkpoints/fusion/fusion_best.pt",
)

def check_runtime():
    errors = []
    for name in MODULES:
        try:
            import_module(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    if errors:
        raise SystemExit("Inference dependencies unavailable. Start using python launch_demo.py.\n" + "\n".join(errors))
    missing = [p for p in CHECKPOINTS if not (ROOT / p).is_file()]
    if missing:
        print("WARNING: affected inference tabs will be unavailable; trained checkpoints missing:\n" + "\n".join(missing))

def runtime_error(exc):
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "Inference dependencies unavailable. Restart using the managed demo launcher."
    if isinstance(exc, FileNotFoundError):
        return "A required inference artifact is missing. No model score was generated."
    return f"Inference failed ({type(exc).__name__}). No model score was generated."
