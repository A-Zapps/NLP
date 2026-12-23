"""Print the model's 62 region_sub class names (for building the country CSV)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.model_loader import get_resources  # noqa: E402

if __name__ == "__main__":
    names = get_resources().region_map["names"]
    print(len(names))
    for i, name in enumerate(names):
        print(f"{i:2d} {name}")
