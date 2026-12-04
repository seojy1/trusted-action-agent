"""a long model lead sent together with a WRITE call must not push the
[확정][취소] card out of the confirmation (1:1 channel chat does not render quickReplies)."""
from __future__ import annotations

import asyncio
import dataclasses

from trusted_action_agent.interfaces import QR_CANCEL, QR_CONFIRM
from trusted_action_agent.kakao.skill import validate_skill_response

LONG_LEAD = "\n".join(
    f"• {i}번 좌석 안내: 열람실에서 조용히 이용해 주세요. 사용을 마치면 다음 이용객을 위해 자리를 정리해 주세요." * 2
    for i in range(1, 13))  # ~1,400 chars of model text sent together with reserveSeat(seat)


def _cards(sr):
    return [o["textCard"] for o in sr["template"]["outputs"] if "textCard" in o]


def test_long_model_lead_keeps_the_confirm_card_e2e() -> None:
    from scripts import HarnessOptions, LocalBot

    from examples.library.fake_model import DEMO_SCRIPT

    rules = [dataclasses.replace(r, text=LONG_LEAD) if any(call["name"] == "reserveSeat" for call in r.tool_calls) else r for r in DEMO_SCRIPT.rules]
    script = dataclasses.replace(DEMO_SCRIPT, rules=rules)

    async def run():
        bot = await LocalBot.create(HarnessOptions(env={"BUTTON_STYLE": "both"}, transport="local", fake_script=script))
        try:
            return await bot.send("u-lead", "A1 좌석 예약")
        finally:
            await bot.close()

    turn = asyncio.run(run())
    sr = turn.reply.skill_response
    assert validate_skill_response(sr) == []
    assert "진행하려면 [확정]" in "\n".join(turn.texts)  # it IS the confirmation prompt
    pairs = [[b["label"] for b in c["buttons"]] for c in _cards(sr)]
    assert [QR_CONFIRM, QR_CANCEL] in pairs, f"no [확정][취소] card; outputs={[list(o) for o in sr['template']['outputs']]}"
