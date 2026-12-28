"""Branch 3b: block-DCT patches -> CNN -> 512-d spectral token.

The files import each other by bare name (`from dct_config import ...`), so the folder is put on sys.path here.
That keeps `python train.py` working from inside the folder and `import src.branch3_dct...` working from the root.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
