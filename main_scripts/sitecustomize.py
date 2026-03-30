import sys\nfrom pathlib import Path\nroot = Path(__file__).resolve().parents[1]\nroot_str = str(root)\nif root_str not in sys.path:\n    sys.path.append(root_str)\n
