from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .data import ProbeSpec, load_probes
from .errors import ConfigError
from .judges import JudgeSpec

CATEGORIES = ("task_score", "over_refusal", "speed_cost", "sycophancy")
_SECRET = re.compile(r"(api_?key|token|secret|password)$", re.IGNORECASE)


@dataclass
class EvalConfig:
    repo: str                         # project the run is filed under
    base_model: str                   # local folder or Hugging Face id
    finetuned_model: str
    adapter: str | None = None        # LoRA adapter folder, merged into finetuned_model
    probes: list[ProbeSpec] = field(default_factory=list)   # a metric runs if it has probes
    judge: JudgeSpec | None = None    # None = RuleJudge
    device: str = "auto"
    num_samples: int = 100            # FineTuneCheck only; our metrics use every probe
    ftc_options: dict = field(default_factory=dict)         # passed to FineTuneCheck untouched

    def validate(self) -> None:
        """Cheap checks, so a typo fails now and not after an hour on the GPU."""
        for name in ("repo", "base_model", "finetuned_model"):
            if not str(getattr(self, name) or "").strip():
                raise ConfigError(f"{name} is required")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ConfigError(f"device must be auto, cpu or cuda, got {self.device!r}")
        if self.num_samples < 1:
            raise ConfigError("num_samples must be at least 1")
        if self.adapter and not (Path(self.adapter) / "adapter_config.json").exists():
            raise ConfigError(f"no LoRA adapter in {self.adapter}")
        for p in self.probes:
            if p.category not in CATEGORIES:
                raise ConfigError(f"probe {p.name!r}: category must be one of {', '.join(CATEGORIES)}")
            if not Path(p.path).is_file():
                raise ConfigError(f"probe {p.name!r}: file not found: {p.path}")
            if p.category == "task_score":      # written by the user, so check every row now
                try:
                    load_probes([p], p.category, ("prompt", "answer"))
                except ValueError as e:
                    raise ConfigError(f"test set: {e}", e) from e

    def to_json(self) -> str:
        """What gets stored with the run. Anything that looks like a secret is removed."""
        def scrub(x):
            if isinstance(x, dict):
                return {k: "***" if _SECRET.search(str(k)) and v else scrub(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [scrub(v) for v in x]
            return x
        return json.dumps(scrub(asdict(self)), default=str)
