"""Piped input to scripts/run_local_chat.py (Windows consoles: cp949 code page, BOM from PowerShell)."""
from __future__ import annotations

import io

import pytest

from scripts.run_local_chat import main, piped_lines


def piped(text: str) -> io.TextIOWrapper:
    """A non-terminal stdin as a cp949 console opens it, carrying UTF-8 bytes."""
    return io.TextIOWrapper(io.BytesIO(text.encode("utf-8")), encoding="cp949")


def test_piped_lines_are_utf8_without_bom_or_line_endings() -> None:
    lines = list(piped_lines(piped("\ufeff빈자리 조회\r\n\ufeff확정\n\n마지막 줄")))
    assert lines == ["빈자리 조회", "확정", "", "마지막 줄"]


def test_piped_chat_reads_korean_from_a_cp949_stdin(monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", piped("\ufeff빈자리 조회\n"))
    assert main(["--log-dir="]) == 0
    out = capsys.readouterr().out
    assert "나> 빈자리 조회" in out and "\ufeff" not in out and "봇> " in out
