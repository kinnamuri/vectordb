#!/usr/bin/env python3
"""Pre-commit security guard that blocks sensitive files and common API key patterns."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ALLOWED_ENV_FILES = {".env.example", ".env.sample", ".env.template"}

SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks", ".sqlite", ".sqlite3", ".db"}
SENSITIVE_FILENAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".htpasswd"}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Private Key Block", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("Anthropic API Key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OpenAI API Key", re.compile(r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("Google AI / OAuth Token", re.compile(r"\bAQ\.[A-Za-z0-9_-]{20,}\b")),
    ("AWS Access Key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
]

_ALLOWLIST_MARKER = "pragma: allowlist secret"


def scan_file(path: Path) -> list[str]:
    """Return a list of security findings for a single file path."""
    findings: list[str] = []
    name = path.name

    if (name == ".env" or name.startswith(".env.")) and name not in ALLOWED_ENV_FILES:
        findings.append(f"{path}: committing environment file '{name}' is blocked.")
        return findings

    if name in SENSITIVE_FILENAMES or path.suffix.lower() in SENSITIVE_EXTENSIONS:
        findings.append(f"{path}: committing sensitive file type '{name}' is blocked.")
        return findings

    if not path.is_file():
        return findings

    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return findings

    for lineno, line in enumerate(text.splitlines(), start=1):
        if _ALLOWLIST_MARKER in line:
            continue
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append(f"{path}:{lineno}: potential {label} detected.")
    return findings


def main(argv: list[str]) -> int:
    all_findings: list[str] = []
    for raw_path in argv:
        all_findings.extend(scan_file(Path(raw_path)))

    if all_findings:
        print("Security pre-commit check failed:", file=sys.stderr)
        for item in all_findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
