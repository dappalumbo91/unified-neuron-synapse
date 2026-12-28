"""Verify repository contains no local absolute paths, raw data, or secrets."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Human_Cortical_Microcircuit_Research", re.IGNORECASE),
    re.compile(r"/workspace/human_cortical_microcircuit"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "dist", "build"}
TEXT_EXTS = {".md", ".py", ".json", ".yml", ".yaml", ".toml", ".cff", ".txt", ".csv", ".jsonl"}

violations = []
for p in ROOT.rglob("*"):
    if any(part in SKIP_DIRS for part in p.parts):
        continue
    if p.is_file() and p.suffix.lower() in TEXT_EXTS:
        if p.name == "check_hygiene.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{p.relative_to(ROOT)}: matched {pat.pattern!r}")

if violations:
    print("HYGIENE CHECK FAILED:")
    for v in violations:
        print("  -", v)
    sys.exit(1)
print("HYGIENE CHECK PASSED: 0 violations.")
