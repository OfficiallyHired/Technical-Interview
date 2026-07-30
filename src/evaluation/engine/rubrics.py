"""Pure I/O: load a rubric YAML file from disk. No LangChain imports."""

from pathlib import Path

import yaml


def load_rubric(name: str, base_path: Path | None = None) -> dict:
    """Read configs/rubrics/{name}.yaml and return the parsed dict as-is."""
    if base_path is None:
        pkg_base = Path(__file__).resolve().parents[2] / "configs" / "rubrics"
        if pkg_base.exists():
            base_path = pkg_base
        else:
            base_path = Path("configs/rubrics")

    path = base_path / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Rubric file not found: {path.resolve()}. "
            f"Available rubrics: {[p.stem for p in base_path.glob('*.yaml')]}"
        )
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

