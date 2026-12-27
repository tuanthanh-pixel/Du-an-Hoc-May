"""Canh Rừng detection, evaluation, and deployment tools."""
from pathlib import Path

# Let python -m src.run_e* find old command names without changing sys.path.
__path__.append(str(Path(__file__).with_name("legacy_cli")))
