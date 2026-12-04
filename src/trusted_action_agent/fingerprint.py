"""Fingerprint source and effective settings without retaining secret values."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "FORMAT",
    "PACKAGE_ROOT",
    "source_files",
    "normalise",
    "code_fingerprint",
    "file_hashes",
    "config_view",
    "config_fingerprint",
    "fingerprint",
    "main",
]

FORMAT = "fp1"
HASH_HEX = 32
FILE_HASH_HEX = 16
PACKAGE_ROOT = Path(__file__).resolve().parent

#: (section, field) pairs that are secrets or derived only from secrets (or volatile: app_version).
_DROP: frozenset[tuple[str, str]] = frozenset({
    ("ops", "healthcheck_url"), ("ops", "alert_webhook_url"), ("ops", "app_version"),
    ("gateway", "token"), ("callback", "bot_token"),
    ("tools", "api_key"), ("tools", "customer_ref_salt"),
    ("guard", "canary"),
    ("webhook", "required_headers"), ("webhook", "path"),
})
#: safety net for fields added later: anything named like a secret is dropped wherever it appears
_SECRET_NAME = re.compile(r"(?i)(?:^|_)(?:token|secret|salt|canary|password|passwd|credentials?|cookie|key|"
                          r"webhook_url|healthcheck_url)$")  # "max_tokens" / "api_key_header" stay
#: env keys read outside Settings that change behaviour (non-secret)
_EXTRA_ENV = ("LOOP_WATCHDOG_S", "AUDIO_TRANSCRIBE_MODEL")
#: settings fields that name files whose CONTENT is configuration
_CONFIG_FILES = (("tools", "spec_path"), ("tools", "overrides_path"), ("agent", "domain_rules_path"))
_MIN_SCRUB_LEN = 6


def normalise(data: bytes) -> bytes:
    """Drop a UTF-8 BOM and turn CRLF / lone CR into LF (Windows and Linux checkouts hash the same)."""
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _short(digest: Any, n: int = HASH_HEX) -> str:
    return digest.hexdigest()[:n]


def source_files(root: Path | str | None = None) -> list[tuple[str, Path]]:
    """(POSIX relative path, file) for every ``*.py`` under ``root`` (default: this package), sorted."""
    base = Path(root) if root is not None else PACKAGE_ROOT
    files = [p for p in base.rglob("*.py") if p.is_file() and "__pycache__" not in p.relative_to(base).parts]
    return sorted(((p.relative_to(base).as_posix(), p) for p in files), key=lambda item: item[0])


def code_fingerprint(root: Path | str | None = None) -> dict[str, Any]:
    digest = hashlib.sha256(FORMAT.encode() + b"\0code\0")
    count = 0
    for rel, path in source_files(root):
        content = normalise(path.read_bytes())
        digest.update(rel.encode("utf-8") + b"\0" + str(len(content)).encode() + b"\0" + content + b"\0")
        count += 1
    return {"code_hash": _short(digest), "code_files": count}


def file_hashes(root: Path | str | None = None) -> dict[str, str]:
    """Per-file hashes (16 hex, normalised content) to find WHICH file differs when code_hash does."""
    return {rel: hashlib.sha256(normalise(path.read_bytes())).hexdigest()[:FILE_HASH_HEX]
            for rel, path in source_files(root)}


def _strip_secret_names(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_secret_names(v) for k, v in value.items() if not _SECRET_NAME.search(str(k))}
    if isinstance(value, (list, tuple)):
        return [_strip_secret_names(v) for v in value]
    return value


def config_view(settings: Any) -> dict[str, Any]:
    """The effective settings that go into config_hash (JSON-ready, no secrets)."""
    from trusted_action_agent.config import _SECTIONS, _plain

    view: dict[str, Any] = {}
    for section in _SECTIONS:
        data = _plain(getattr(settings, section))
        view[section] = {k: v for k, v in data.items() if (section, k) not in _DROP}
    env = getattr(settings, "env", {}) or {}
    view["env_extra"] = {key: (env.get(key) or "").strip() for key in _EXTRA_ENV}
    return _strip_secret_names(view)


def _file_hash(path_text: str | None, base_dir: Path | None) -> str:
    if not path_text:
        return "none"
    path = Path(path_text)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    try:
        return hashlib.sha256(normalise(path.read_bytes())).hexdigest()[:FILE_HASH_HEX]
    except OSError:
        return "missing"


def config_fingerprint(settings: Any, *, base_dir: Path | str | None = None) -> dict[str, Any]:
    """config_hash + the per-file hashes of the config files it covers. Relative paths resolve against
    ``base_dir`` (default: the working directory, as the running agent does)."""
    from trusted_action_agent.config import secret_values

    base = Path(base_dir) if base_dir is not None else None
    view = config_view(settings)
    files = {f"{section}.{name}": _file_hash(getattr(getattr(settings, section), name, None), base)
             for section, name in _CONFIG_FILES}
    text = json.dumps({"settings": view, "files": files}, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    try:
        secrets = [s for s in secret_values(settings) if len(s) >= _MIN_SCRUB_LEN]
    except Exception:  # noqa: BLE001 - never block startup over the safety net
        secrets = []
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "<secret>")
    digest = hashlib.sha256(FORMAT.encode() + b"\0config\0" + text.encode("utf-8"))
    return {"config_hash": _short(digest), "config_files": files}


def fingerprint(settings: Any, *, root: Path | str | None = None, base_dir: Path | str | None = None
                ) -> dict[str, Any]:
    """Both hashes; never raises (a failure becomes {"error": ...})."""
    out: dict[str, Any] = {"format": FORMAT}
    try:
        out.update(code_fingerprint(root))
    except Exception as exc:  # noqa: BLE001
        out["code_error"] = type(exc).__name__
    try:
        out.update(config_fingerprint(settings, base_dir=base_dir))
    except Exception as exc:  # noqa: BLE001
        out["config_error"] = type(exc).__name__
    return out


# ------------------------------------------------------------------------------------------------
# python -m trusted_action_agent.fingerprint  (code only; no env, no settings, no network)
# ------------------------------------------------------------------------------------------------


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m trusted_action_agent.fingerprint",
        description="Print the code hash of src/trusted_action_agent (same recipe as the app.fingerprint log line). "
                    "For code + config use: python -m trusted_action_agent --fingerprint",
    )
    parser.add_argument("--root", default=None, help="package directory to hash (default: the imported trusted_action_agent)")
    parser.add_argument("--files", action="store_true", help="also list per-file hashes (to find what differs)")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root) if args.root else None
    if root is not None and not root.is_dir():
        print(f"fingerprint: not a directory: {root}", file=sys.stderr)
        return 2
    out: dict[str, Any] = {"format": FORMAT, **code_fingerprint(root),
                           "root": str(root if root is not None else PACKAGE_ROOT)}
    if args.files:
        out["files"] = file_hashes(root)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
