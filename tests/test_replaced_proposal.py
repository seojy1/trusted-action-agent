"""A new proposal that replaces a different request still waiting for [확정] says so.

One pending row per conversation: a new WRITE proposal replaces the older one, while the older card's [확정] button
still sits in the chat and sends the same "확정", which then confirms the NEW request. So the new confirmation
carries one line right above its T06 text (below the model's own text): prompts.PROPOSAL_REPLACED, "앞서 보여 드린
요청은 이 요청으로 바뀌었어요." Only when a different pending request was actually replaced: not on the first proposal,
not when the same request (endpoint + args) is proposed again, not on a re-shown prompt, not after the older one expired,
and not over an unknown row (that request was already sent, so it cannot be said to have been swapped). Buttons and
their messageText stay the same; the line is stored in the history with the rest of the confirmation, like T06 itself.
"""
from __future__ import annotations

import asyncio
from typing import Any

from trusted_action_agent.agent import prompts
from trusted_action_agent.interfaces import QR_CANCEL, QR_CONFIRM, ActionResult, ToolCall
from trusted_action_agent.kakao.skill import validate_skill_response
from tests.test_agent_handler import (  # noqa: F401 - fake_templates / rig: fixtures used by name
    Rig,
    _propose_order,
    _tool_response,
    fake_templates,
    rig,
)
from tests.test_cancel_word import ABORT

LINE = "앞서 보여 드린 요청은 이 요청으로 바뀌었어요."


def _line() -> str:
    return prompts.PROPOSAL_REPLACED


async def test_a_different_request_over_a_pending_one_says_it_replaced_it(rig: Rig) -> None:
    first = await _propose_order(rig)  # A: createOrder(Q-test01)
    assert _line() == LINE
    assert first.plan is not None and LINE not in first.plan.text  # the first proposal: no line
    out = await rig.say("주문 취소해 주세요")  # B: the model proposes cancelOrder; A is replaced
    assert out.stage == "confirm_prompt" and out.plan is not None, out
    # the model's own text first, then the line right above the new T06 text
    assert out.plan.text.startswith(f"주문 취소를 도와드릴게요.\n\n{LINE}\n\n[T06] ")
    assert out.plan.text.count(LINE) == 1 and "주문 DEMO-20300101-0001 취소할까요?" in out.plan.text
    assert out.plan.quick_replies == [QR_CONFIRM, ABORT]  # buttons unchanged
    assert out.plan.meta["button_cards"][0]["labels"] == [QR_CONFIRM, ABORT]
    assert (await rig.history())[-1] == ("assistant", out.plan.text)  # stored like the T06 text
    row = await rig.pending()
    assert row is not None and row.endpoint_id == "cancelOrder"
    done = await rig.say("확정")  # [확정] confirms B (and only B)
    assert done.stage == "confirm_executed"
    assert [c[0] for c in rig.actions.calls if c[0] in ("createOrder", "cancelOrder")] == ["cancelOrder"]


async def test_an_amended_request_on_the_same_endpoint_says_it_replaced_it(rig: Rig) -> None:
    await _propose_order(rig)  # createOrder(Q-test01)
    rig.provider.enqueue(_tool_response([ToolCall("amend-1", "createOrder", {"quote_id": "Q-test02"})]))
    out = await rig.say("2박스로 바꿔 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None, out
    assert out.plan.text.startswith(f"{LINE}\n\n[T06] ") and "Q-test02" in out.plan.text  # no model text: line first
    assert out.plan.quick_replies == [QR_CONFIRM, QR_CANCEL]
    row = await rig.pending()
    assert row is not None and row.args["quote_id"] == "Q-test02"


async def test_the_same_request_proposed_again_gets_no_line(rig: Rig) -> None:
    await _propose_order(rig)
    first = await rig.pending()
    again = await rig.say("복사용지 주문해 주세요")  # the model proposes createOrder(Q-test01) again: the same request
    assert again.stage == "confirm_prompt" and again.plan is not None, again
    row = await rig.pending()
    assert row is not None and row.args == first.args and row.nonce != first.nonce  # a new row, the same request
    assert LINE not in again.plan.text and _line() == LINE


async def test_a_reshown_prompt_gets_no_line(rig: Rig) -> None:  # the same row shown again
    await _propose_order(rig)
    assert LINE in (await rig.say("주문 취소해 주세요")).plan.text  # type: ignore[union-attr]
    again = await rig.say("네")  # plain agreement: the cancellation's prompt once more, no LLM call
    assert again.stage == "confirm_prompt" and again.plan is not None and again.llm_calls == 0
    assert LINE not in again.plan.text and _line() == LINE


async def test_an_expired_request_is_not_replaced(rig: Rig) -> None:
    await _propose_order(rig)
    rig.clock_ts.now += 601.0  # A expired: nothing is waiting any more
    out = await rig.say("주문 취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None
    assert LINE not in out.plan.text and _line() == LINE


async def test_an_unknown_request_replaced_gets_no_line(rig: Rig) -> None:
    """The unknown row was already sent (it may have landed): "바뀌었어요" would claim it was swapped."""
    await _propose_order(rig)
    rig.actions.queue("createOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    out = await rig.say("주문 취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None and out.plan.text.startswith("주문 취소를 도와드릴게요.")
    assert LINE not in out.plan.text and _line() == LINE
    row = await rig.pending()
    assert row is not None and row.endpoint_id == "cancelOrder"


async def test_a_recheck_that_takes_the_place_of_a_pending_request_says_it_replaced_it(rig: Rig) -> None:
    """The same-request guard puts an unknown request back as the live row (reopen_unknown). When a
    DIFFERENT request was still waiting for [확정], that card's [확정] now re-checks the unknown one: same line."""
    await _propose_order(rig)  # X: createOrder(Q-test01)
    rig.actions.queue("createOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    a = await rig.say("주문 취소해 주세요")  # A: cancelOrder takes the unknown row's place (no line: X was sent)
    assert a.plan is not None and LINE not in a.plan.text
    out = await rig.say("복사용지 주문해 주세요")  # X again: a re-check of X (original key) replaces the pending A
    assert out.error == "duplicate_of_unknown" and out.plan is not None, out
    assert out.plan.template_id == "confirm_unknown_pending"
    assert out.plan.text.startswith(f"{_line()}\n\n[confirm_unknown_pending] ") and out.plan.text.count(LINE) == 1
    assert (await rig.history())[-1] == ("assistant", out.plan.text)
    row = await rig.pending()
    assert row is not None and (row.endpoint_id, row.status) == ("createOrder", "unknown")


async def test_a_recheck_that_replaces_no_pending_request_gets_no_line(rig: Rig) -> None:
    await _propose_order(rig)
    rig.actions.queue("createOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    live = await rig.say("복사용지 주문해 주세요")  # its own unknown row comes back (nothing replaced)
    assert live.error == "duplicate_of_unknown" and live.plan is not None and LINE not in live.plan.text
    assert (await rig.say("취소")).plan.template_id == "confirm_cancel_unknown"  # type: ignore[union-attr]
    reopened = await rig.say("복사용지 주문해 주세요")  # reopened from the log over no row at all
    assert reopened.error == "duplicate_of_unknown" and reopened.plan is not None and LINE not in reopened.plan.text


async def test_a_lone_proposal_gets_no_line(rig: Rig) -> None:
    out = await rig.say("주문 취소해 주세요")
    assert out.plan is not None and out.plan.text.startswith("주문 취소를 도와드릴게요.\n\n[T06] ")
    assert LINE not in out.plan.text


# ---------------------------------------------------------------------------------------------
# end to end: real templates, real handler wiring, skill response (the [확정] card keeps its slot)
# ---------------------------------------------------------------------------------------------


def test_replacement_line_e2e_keeps_the_confirm_card() -> None:
    from scripts import HarnessOptions, LocalBot

    async def run() -> list[Any]:
        bot = await LocalBot.create(HarnessOptions(env={"BUTTON_STYLE": "both"}, transport="local"))
        try:
            return [await bot.send("u-rp", text) for text in ("A1 좌석 예약", "A1 예약 취소")]
        finally:
            await bot.close()

    order, cancel = asyncio.run(run())
    assert order.template_id == "T06" and LINE not in "\n".join(order.texts)
    assert cancel.template_id == "T06", cancel.texts
    text = "\n".join(cancel.texts)
    assert f"{LINE}\n\nA1 좌석 예약을 취소할까요?" in text and text.count(LINE) == 1
    sr = cancel.reply.skill_response
    assert validate_skill_response(sr) == []
    pairs = [[b["label"] for b in o["textCard"]["buttons"]] for o in sr["template"]["outputs"] if "textCard" in o]
    assert [QR_CONFIRM, ABORT] in pairs
    assert all(b["messageText"] == b["label"] for o in sr["template"]["outputs"] if "textCard" in o
               for b in o["textCard"]["buttons"])


def test_replacement_line_with_a_long_model_lead_keeps_the_confirm_card() -> None:
    """The line rides with the T06 text, so a lead clipped to one bubble (tests/test_confirm_card_long_lead.py) still
    leaves the third output slot to the [확정][그만두기] card."""
    import dataclasses

    from scripts import HarnessOptions, LocalBot

    from examples.library.fake_model import DEMO_SCRIPT
    from tests.test_confirm_card_long_lead import LONG_LEAD

    rules = [dataclasses.replace(r, text=LONG_LEAD) if any(call["name"] == "cancelReservation" for call in r.tool_calls) else r
             for r in DEMO_SCRIPT.rules]
    assert rules != list(DEMO_SCRIPT.rules)
    script = dataclasses.replace(DEMO_SCRIPT, rules=rules)

    async def run() -> Any:
        bot = await LocalBot.create(HarnessOptions(env={"BUTTON_STYLE": "both"}, transport="local", fake_script=script))
        try:
            assert (await bot.send("u-rl", "A1 좌석 예약")).template_id == "T06"
            return await bot.send("u-rl", "A1 예약 취소")
        finally:
            await bot.close()

    turn = asyncio.run(run())
    text = "\n".join(turn.texts)
    assert turn.template_id == "T06" and LINE in text and "진행하려면 [확정]" in text, turn.texts
    sr = turn.reply.skill_response
    assert validate_skill_response(sr) == []
    pairs = [[b["label"] for b in o["textCard"]["buttons"]] for o in sr["template"]["outputs"] if "textCard" in o]
    assert [QR_CONFIRM, ABORT] in pairs, [list(o) for o in sr["template"]["outputs"]]
