"""Terminal chat with the bot running in this process.

    uv run python -m scripts.run_local_chat                    # TEST_MODE: fake LLM + mock action server
    uv run python -m scripts.run_local_chat --real             # real LLM keys from .env, still the mock
    uv run python -m scripts.run_local_chat --say "빈자리 조회" --say "A1 좌석 예약" --say "확정"

Every message becomes a ``KakaoEvent(source="local", callback_token="local-<n>")`` handed to the real
Dispatcher -> TurnHandler -> LLM -> tools pipeline; the SkillResponse that would have been POSTed to Kakao
is captured and printed (bubbles, quick replies, stage/latency/action-server calls). Typing a quick-reply
label (or ``/2`` for the second one) sends it as text, exactly like a tap in KakaoTalk.

Piped input (stdin not a terminal) is read as UTF-8 whatever the console code page, one message per
line; a leading BOM (PowerShell pipes) is dropped.

Replies are captured locally (nothing is posted to Kakao) and the action API is the in-process mock of
examples/library unless --action-base-url is given; a non-local action server also needs
--allow-remote-action.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
from pathlib import Path
from typing import Iterator, Sequence, TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import (  # noqa: E402
    OUT_DIR,
    HarnessError,
    HarnessOptions,
    LocalBot,
    Turn,
    configure_console,
    configure_logging,
)

HELP = """명령어
  /help          이 도움말
  /quit          종료 (/exit, /q)
  /user <키>     사용자 바꾸기 (대화 이력·확인 대기는 사용자별)
  /new           새 사용자로 시작
  /join          채팅방 입장 이벤트(CHAT_JOIN) 보내기
  /1 ~ /9        마지막 응답의 n번째 바로가기(퀵리플라이)를 누른 것처럼 보내기
  /raw           SkillResponse JSON 보기 켜기/끄기
  /actions       지금까지 액션 서버에 보낸 요청 목록
  /stats         디스패처·LLM 사용량·알림 현황
그 밖의 입력은 모두 사용자 메시지로 보냅니다. 바로가기 라벨을 그대로 입력해도 됩니다."""


def piped_lines(stream: TextIO) -> Iterator[str]:
    """Lines of a piped stdin, read as UTF-8 (a cp949 console code page breaks Korean text), without the
    line ending or a leading U+FEFF."""
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
    for line in stream:
        yield line.rstrip("\r\n").lstrip("\ufeff")


def render_turn(turn: Turn, *, raw: bool = False, meta: bool = True) -> str:
    """Human-readable view of one turn (bubbles, quick replies, problems, stage line)."""
    lines: list[str] = []
    if turn.accepted is False:
        lines.append("봇> (중복 이벤트로 판단되어 응답하지 않았어요)")
    elif not turn.replies:
        lines.append("봇> (응답 없음: 시간 초과)")
    for index, reply in enumerate(turn.replies):
        if index:
            lines.append("봇> !! 같은 콜백 토큰으로 응답이 한 번 더 왔어요 (이중 발송)")
        for i, text in enumerate(reply.texts or ["(빈 응답)"]):
            body = text.splitlines() or [""]
            lines.append(("봇> " if i == 0 else " ㄴ> ") + body[0])
            lines.extend("    " + line for line in body[1:])
        if reply.quick_replies:
            lines.append("    바로가기: " + "  ".join(f"{n}) {label}" for n, label in enumerate(reply.quick_replies, 1)))
        if reply.problems:
            lines.append("    !! 형식 위반: " + "; ".join(reply.problems[:3]))
        if reply.result is not None and not reply.result.ok:
            lines.append(f"    !! 콜백 결과: {reply.result.error_class}")
        if raw:
            lines.append(json.dumps(reply.skill_response, ensure_ascii=False, indent=2))
    if meta:
        bits: list[str] = []
        if turn.stage:
            bits.append(turn.stage)
        if turn.template_id:
            bits.append(turn.template_id)
        if turn.outcome is not None:
            bits.append(f"LLM {turn.outcome.llm_calls}회")
            bits.append(f"도구 {turn.outcome.tool_calls}회")
            guard = turn.outcome.guard
            if guard is not None and getattr(guard.verdict, "value", guard.verdict) != "allow":
                bits.append(f"guard {getattr(guard.verdict, 'value', guard.verdict)}/{guard.category}")
        if turn.latency_ms is not None:
            bits.append(f"{turn.latency_ms:.0f} ms")
        if turn.actions:
            bits.append("액션: " + ", ".join(call.signature() for call in turn.actions))
        if bits:
            lines.append("    (" + " · ".join(bits) + ")")
    return "\n".join(lines)


class Chat:
    def __init__(self, bot: LocalBot, runner: asyncio.Runner, args: argparse.Namespace) -> None:
        self.bot = bot
        self.runner = runner
        self.args = args
        self.user: str = args.user
        self.raw: bool = args.raw
        self.last_quick_replies: list[str] = []
        self.missing = 0

    # -- modes ------------------------------------------------------------------------------

    def run(self) -> int:
        if self.args.say:
            for text in self.args.say:
                print(f"나> {text}")
                self.send(text)
            return 0 if self.missing == 0 else 1
        if not sys.stdin.isatty():
            for text in piped_lines(sys.stdin):
                if text.strip():
                    print(f"나> {text}")
                    if not self.handle(text):
                        break
            return 0 if self.missing == 0 else 1
        self.banner()
        while True:
            try:
                text = input("나> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if text.strip() and not self.handle(text):
                return 0

    def banner(self) -> None:
        settings = self.bot.settings
        assert settings is not None
        providers = sorted(getattr(self.bot.runtime.router, "providers", {}) or {}) if self.bot.runtime else []
        chain = ", ".join(f"{m.provider}:{m.model}" for m in settings.llm.main_chain)
        action = "in-process mock" if self.bot.mock is not None else settings.tools.base_url
        print(f"[로컬 채팅] 모드={'REAL LLM' if self.args.real else 'TEST_MODE(가짜 LLM)'} · 모델={chain} "
              f"· providers={providers} · 액션 서버={action}")
        print(f"[로컬 채팅] 사용자={self.user} · DB={settings.store.path} · /help 로 명령어 보기, /quit 로 종료")
        if self.bot.mock_today_line():
            print(f"[로컬 채팅] {self.bot.mock_today_line()}")

    # -- input handling ---------------------------------------------------------------------

    def handle(self, text: str) -> bool:
        """Process one input line; False = quit."""
        stripped = text.strip()
        if not stripped.startswith("/"):
            self.send(text)
            return True
        command, _, rest = stripped.partition(" ")
        command = command.lower()
        if command in ("/quit", "/exit", "/q"):
            return False
        if command == "/help":
            print(HELP)
        elif command == "/user" and rest.strip():
            self.user = rest.strip()
            print(f"(사용자: {self.user})")
        elif command == "/new":
            self.user = "local-user-" + secrets.token_hex(3)
            print(f"(새 사용자: {self.user})")
        elif command == "/join":
            self.show(self.runner.run(self.bot.join(self.user, timeout=self.args.timeout)))
        elif command == "/raw":
            self.raw = not self.raw
            print(f"(SkillResponse JSON 보기: {'켬' if self.raw else '끔'})")
        elif command == "/actions":
            calls = self.bot.actions.calls
            print("\n".join(f"  {call.signature()}" for call in calls) if calls else "  (요청 없음)")
        elif command == "/stats":
            self.stats()
        elif command[1:].isdigit():
            index = int(command[1:]) - 1
            if 0 <= index < len(self.last_quick_replies):
                label = self.last_quick_replies[index]
                print(f"나> {label}")
                self.send(label)
            else:
                print("(그 번호의 바로가기가 없어요)")
        else:
            print(HELP)
        return True

    def send(self, text: str) -> None:
        try:
            turn = self.runner.run(self.bot.send(self.user, text, timeout=self.args.timeout))
        except KeyboardInterrupt:
            print("\n(중단)")
            return
        self.show(turn)

    def show(self, turn: Turn) -> None:
        if not turn.replies and turn.accepted is not False:
            self.missing += 1
        if turn.quick_replies:
            self.last_quick_replies = list(turn.quick_replies)
        print(render_turn(turn, raw=self.raw))

    def stats(self) -> None:
        runtime = self.bot.runtime
        if runtime is None:
            return
        print(json.dumps({
            "dispatcher": dict(getattr(runtime.dispatcher, "stats", {}) or {}),
            "usage": self.bot.usage_totals(),
            "router": runtime.router.status(),
            "alerts": self.bot.alerts,
        }, ensure_ascii=False, indent=2, default=str))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="run_local_chat.py", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true",
                        help="use real LLM providers (API keys from --env-file / process env); default: fake LLM")
    parser.add_argument("--env-file", default=None,
                        help="env file layered under the process env (default: .env with --real, none otherwise)")
    parser.add_argument("--user", default="local-user-1", help="botUserKey to chat as (default: local-user-1)")
    parser.add_argument("--action-base-url", default=None,
                        help="action server base URL (default: the in-process mock action server)")
    parser.add_argument("--action-api-key", default=None, help="X-API-Key for --action-base-url (default: ACTION_API_KEY)")
    parser.add_argument("--allow-remote-action", action="store_true",
                        help="allow a non-local --action-base-url")
    parser.add_argument("--db", default=":memory:", help="SQLite path (default: in-memory, nothing persists)")
    parser.add_argument("--say", action="append", default=[], metavar="TEXT",
                        help="send this message and exit (repeatable, in order)")
    parser.add_argument("--raw", action="store_true", help="also print the SkillResponse JSON")
    parser.add_argument("--timeout", type=float, default=None, help="seconds to wait for each reply")
    parser.add_argument("--log-dir", default=str(OUT_DIR / "logs"),
                        help="JSONL log directory (default: evals/out/logs; '' = no log file)")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_console()
    env_file = args.env_file if args.env_file is not None else (".env" if args.real else None)
    if env_file and not Path(env_file).is_file():
        if args.env_file is not None:
            print(f"run_local_chat: env file not found: {env_file}", file=sys.stderr)
            return 2
        env_file = None  # --real without a .env: process environment only
    opts = HarnessOptions(
        real=args.real, env_file=env_file, db_path=args.db, action_base_url=args.action_base_url,
        allow_remote_action=args.allow_remote_action, action_api_key=args.action_api_key,
        reply_timeout_s=args.timeout,
    )
    configure_logging(args.log_dir or None)
    try:
        with asyncio.Runner() as runner:
            try:
                bot = runner.run(LocalBot.create(opts))
            except HarnessError as exc:
                print(f"run_local_chat: {exc}", file=sys.stderr)
                return 2
            try:
                return Chat(bot, runner, args).run()
            finally:
                runner.run(bot.close())
    finally:
        if args.log_dir:
            from trusted_action_agent.logging_setup import close_logging

            close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
