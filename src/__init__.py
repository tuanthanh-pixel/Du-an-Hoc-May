"""Canh Rừng detection, evaluation, and deployment tools."""
from pathlib import Path

# Resolve legacy python -m commands without changing sys.path.
__path__.append(str(Path(__file__).with_name("legacy_cli")))
