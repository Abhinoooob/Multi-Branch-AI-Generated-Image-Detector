"""Branch 1: frozen CLIP ViT-L/14 -> 768-d embedding -> trainable projection -> 512-d semantic token.

The scripts in this folder import each other by bare name (`from clip_branch import ...`), so the folder is
put on sys.path here. That way they run both directly (`python train_from_cache.py`) and as a package.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
