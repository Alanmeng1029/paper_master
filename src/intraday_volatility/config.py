from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class Settings:
    source_root: Path
    artifact_root: Path
    universe_name: str
    universe_status: str
    indices: tuple[str, ...]
    log_floor: float
    random_seed: int = 42

    @property
    def reference(self) -> Path:
        return self.artifact_root / "reference_v1"

    @property
    def quality(self) -> Path:
        return self.artifact_root / "quality_v1"

    @property
    def rv_base(self) -> Path:
        return self.artifact_root / "rv_base_5m_v1"

    @property
    def rv_panel(self) -> Path:
        return self.artifact_root / "rv_panel_v1"

    @property
    def features(self) -> Path:
        return self.artifact_root / "features_v1"

    @property
    def research_v2(self) -> Path:
        """Immutable root for the formal, corrected research data set."""
        return self.artifact_root / "research_v2"


def load_settings(path: Path) -> Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    artifact = Path(raw["artifact_root"])
    if not artifact.is_absolute():
        artifact = root / artifact
    universe = raw["universe"]
    return Settings(
        source_root=Path(raw["source_root"]), artifact_root=artifact,
        universe_name=universe["name"], universe_status=universe["status"],
        indices=tuple(universe["indices"]), log_floor=float(raw["log_floor"]),
        random_seed=int(raw.get("experiment", {}).get("random_seed", 42)),
    )
