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


def require_model_artifacts(key, checkpoints):
    keys = tuple(checkpoints) if key == "fusion" else (key,)
    paths = [ROOT / checkpoints[k] for k in keys]
    if "echo" in keys:
        from src.echo_config import NORM_STATS_JSON
        paths.append(Path(NORM_STATS_JSON))
    if "mri" in keys:
        from src.mri_config import NORM_STATS_JSON
        paths.append(Path(NORM_STATS_JSON))
    missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Required training artifacts absent: " + ", ".join(missing))
