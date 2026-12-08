"""Optional download utility for verified MIT-licensed MobileGaze pretrained weights."""

import argparse
from pathlib import Path
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.mobilegaze import MOBILEGAZE_WEIGHT_SPECS, load_mobilegaze_pytorch_checkpoint


def main() -> int:
    p = argparse.ArgumentParser(description="Download MIT-licensed MobileGaze weights into models/mobilegaze/")
    p.add_argument(
        "--variant",
        choices=tuple(MOBILEGAZE_WEIGHT_SPECS.keys()),
        default="mobilenetv2",
        help="Weight variant from yakhyo/gaze-estimation releases",
    )
    p.add_argument("--out-dir", type=Path, default=Path("models/mobilegaze"))
    args = p.parse_args()

    spec = MOBILEGAZE_WEIGHT_SPECS[args.variant]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / spec["filename"]
    print(f"Downloading {args.variant} ({spec['license']}) -> {dest} ...")
    urllib.request.urlretrieve(spec["url"], dest)
    if dest.suffix == ".pt":
        _, meta = load_mobilegaze_pytorch_checkpoint(dest, arch=spec["arch"])
        print("Verified PyTorch MobileGaze checkpoint:", meta)
    else:
        print(f"Saved ONNX weights ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
