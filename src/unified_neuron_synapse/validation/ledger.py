"""Standardized 20-field Scientific Results Ledger for Unified Neuron-Synapse Architecture.

Every benchmark, biological correspondence evaluation, and learning demonstration logs
an immutable JSONL record containing all 20 required fields so that negative, null,
and positive outcomes are preserved symmetrically across releases.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REQUIRED_LEDGER_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "architecture_version",
    "mechanisms_enabled",
    "baseline",
    "dataset_and_version",
    "train_validation_test_split",
    "random_seed",
    "hardware",
    "parameters",
    "training_budget",
    "accuracy",
    "learning_rate",
    "memory",
    "compute",
    "training_time",
    "energy",
    "failure_conditions",
    "result",
    "decision",
    "artifact_checksums",
)

VALID_DECISIONS: frozenset[str] = frozenset({"Retain", "Refine", "Reject", "Inconclusive"})

_FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\+Users\\+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\+Human_Cortical_" + r"Microcircuit_Research", re.IGNORECASE),
    re.compile(r"/workspace/" + r"human_cortical_microcircuit"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
)


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LedgerRecord:
    experiment_id: str
    architecture_version: str
    mechanisms_enabled: List[str]
    baseline: str
    dataset_and_version: str
    train_validation_test_split: str
    random_seed: Any
    hardware: Dict[str, Any]
    parameters: Dict[str, Any]
    training_budget: Dict[str, Any]
    accuracy: Dict[str, Any]
    learning_rate: Any
    memory: Dict[str, Any]
    compute: Dict[str, Any]
    training_time: float
    energy: Any
    failure_conditions: Any
    result: str
    decision: str
    artifact_checksums: Dict[str, str]
    recorded_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.recorded_at_utc:
            self.recorded_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.validate()

    def validate(self) -> None:
        data = asdict(self)
        missing = [k for k in REQUIRED_LEDGER_FIELDS if k not in data or data[k] is None]
        if missing:
            raise ValueError(f"LedgerRecord missing required fields: {missing}")
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if not isinstance(self.architecture_version, str) or not self.architecture_version.strip():
            raise ValueError("architecture_version must be a non-empty string")
        if self.decision not in VALID_DECISIONS:
            raise ValueError(f"decision must be one of {sorted(VALID_DECISIONS)}, got {self.decision!r}")
        if not isinstance(self.artifact_checksums, dict):
            raise ValueError("artifact_checksums must be a dict of relative_path -> sha256")
        for k, v in self.artifact_checksums.items():
            if k.startswith("/") or Path(k).is_absolute() or "\\" in k:
                raise ValueError(f"artifact_checksums key must be a POSIX relative path: {k!r}")
            if not isinstance(v, str) or len(v) != 64:
                raise ValueError(f"artifact_checksums[{k!r}] must be a 64-char hex SHA-256")
        serialized = json.dumps(data, sort_keys=True)
        for pat in _FORBIDDEN_PATH_PATTERNS:
            if pat.search(serialized):
                raise ValueError(f"LedgerRecord violates hygiene safeguard: matched {pat.pattern!r}")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


def append_ledger_record(record: LedgerRecord, ledger_path: Path | str) -> Dict[str, Any]:
    """Validate and append one record to an append-only JSONL ledger file."""
    payload = record.to_dict()
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, sort_keys=False) + "\n")
    return payload


def load_ledger(ledger_path: Path | str) -> List[Dict[str, Any]]:
    """Load and validate all records from a JSONL ledger file."""
    p = Path(ledger_path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        missing = [k for k in REQUIRED_LEDGER_FIELDS if k not in obj]
        if missing:
            raise ValueError(f"Line {i} of {p} missing required ledger fields: {missing}")
        if obj["decision"] not in VALID_DECISIONS:
            raise ValueError(f"Line {i} of {p} has invalid decision: {obj['decision']!r}")
        records.append(obj)
    return records


def _fmt_accuracy(acc: Dict[str, Any]) -> str:
    parts = []
    for k, v in list(acc.items())[:4]:
        if isinstance(v, float):
            parts.append(f"{k}={v:.4f}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def render_ledger_markdown(ledger_path: Path | str, md_path: Path | str) -> str:
    """Render a human-readable Markdown summary table from the JSONL ledger."""
    records = load_ledger(ledger_path)
    lines: List[str] = [
        "# Scientific Results Ledger",
        "",
        "Standardized 20-field experimental record for **Unified Neuron-Synapse Architecture**.",
        "Every benchmark, correspondence test, and learning experiment (positive, negative, or null)",
        "is appended to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` and summarized below.",
        "",
        f"**Total Logged Records:** {len(records)}",
        "",
        "| Experiment ID | Version | Mechanisms | Baseline | Primary Metric(s) | Time (s) | Energy | Decision |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for r in records:
        mechs = ", ".join(r["mechanisms_enabled"]) if isinstance(r["mechanisms_enabled"], list) else str(r["mechanisms_enabled"])
        acc_str = _fmt_accuracy(r["accuracy"]) if isinstance(r["accuracy"], dict) else str(r["accuracy"])
        t_sec = f"{float(r['training_time']):.2f}" if isinstance(r["training_time"], (int, float)) else str(r["training_time"])
        energy = r["energy"]
        if isinstance(energy, dict):
            e_str = ", ".join(f"{k}={v}" for k, v in energy.items())
        else:
            e_str = str(energy)
        lines.append(
            f"| `{r['experiment_id']}` | `{r['architecture_version']}` | {mechs} | {r['baseline']} | {acc_str} | {t_sec} | {e_str} | **{r['decision']}** |"
        )

    lines.extend(["", "## Per-Experiment Notes & Failure Conditions", ""])
    for r in records:
        fc = r["failure_conditions"]
        fc_str = ", ".join(fc) if isinstance(fc, list) else str(fc)
        lines.extend([
            f"### `{r['experiment_id']}` (`{r['architecture_version']}` — **{r['decision']}**)",
            f"- **Dataset:** {r['dataset_and_version']}",
            f"- **Split:** {r['train_validation_test_split']} | **Seed(s):** `{r['random_seed']}`",
            f"- **Result:** {r['result']}",
            f"- **Failure conditions:** {fc_str}",
            "",
        ])

    content = "\n".join(lines).rstrip() + "\n"
    out = Path(md_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8", newline="\n")
    return content
