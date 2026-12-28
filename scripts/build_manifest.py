"""Generate SHA-256 manifest for a release version."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "dist", "build"}

def build_manifest(version: str, out_path: Path) -> None:
    files = {}
    for p in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.resolve() != out_path.resolve():
            rel = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            files[rel] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    payload = {
        "project": "unified-neuron-synapse",
        "version": version,
        "file_count": len(files),
        "files": files,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path.relative_to(ROOT)} ({len(files)} files)")

if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "v0.1.0"
    build_manifest(ver, ROOT / "manifests" / f"RELEASE_{ver}_SHA256.json")
