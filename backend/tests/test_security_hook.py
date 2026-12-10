import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_sensitive_files.py"
_SPEC = importlib.util.spec_from_file_location("check_sensitive_files", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_blocks_env_and_sensitive_extensions(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=placeholder\n", encoding="utf-8")
    assert _MOD.scan_file(env_file)

    env_local = tmp_path / ".env.local"
    env_local.write_text("SECRET=1\n", encoding="utf-8")
    assert _MOD.scan_file(env_local)

    key_file = tmp_path / "server.pem"
    key_file.write_text("dummy", encoding="utf-8")
    assert _MOD.scan_file(key_file)

    example_file = tmp_path / ".env.example"
    example_file.write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    assert _MOD.scan_file(example_file) == []


def test_detects_provider_api_keys_and_private_keys(tmp_path: Path):
    # Construct sample patterns dynamically so scanners do not flag this test file
    openai_sample = "sk-" + "AbCdEf1234567890" * 2
    anthropic_sample = "sk-ant-" + "XyZ0987654321" * 2
    google_sample = "AIza" + "SyDummyKey1234567890123456789012345"
    pem_header = "-----BEGIN RSA " + "PRIVATE KEY-----"

    bad_file = tmp_path / "config.py"
    bad_file.write_text(
        f'OPENAI = "{openai_sample}"\n'
        f'ANTHROPIC = "{anthropic_sample}"\n'
        f'GOOGLE = "{google_sample}"\n'
        f'PEM = "{pem_header}"\n',
        encoding="utf-8",
    )

    findings = _MOD.scan_file(bad_file)
    assert len(findings) == 4


def test_allows_clean_code_and_allowlisted_lines(tmp_path: Path):
    sample = "sk-" + "AbCdEf1234567890" * 2
    clean_file = tmp_path / "clean.py"
    clean_file.write_text(
        "API_KEY = ''\n"
        f'FAKE_EXAMPLE = "{sample}"  # pragma: allowlist secret\n',
        encoding="utf-8",
    )
    assert _MOD.scan_file(clean_file) == []
