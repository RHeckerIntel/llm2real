"""llm2real: an LLM-facing tool harness for the bimanual OpenArm."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_ASSETS = PROJECT_ROOT / "assets"
