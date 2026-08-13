"""Pure I/O: load a rubric YAML file from disk. No LangChain imports."""

from pathlib import Path

import yaml

# src/evaluation/rubrics.py -> src/core/eval_rubrics/
_RUBRICS_DIR = Path(__file__).resolve().parent.parent / "core" / "eval_rubrics"


def load_rubric(name: str, base_path: Path | None = None) -> dict:
    """Read src/core/eval_rubrics/{name}.yaml and return the parsed dict as-is."""
    if base_path is None:
        base_path = _RUBRICS_DIR

    path = base_path / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Rubric file not found: {path.resolve()}. "
            f"Available rubrics: {[p.stem for p in base_path.glob('*.yaml')]}"
        )
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
