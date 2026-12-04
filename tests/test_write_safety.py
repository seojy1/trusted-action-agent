"""WRITE safety.

1. A WRITE's 2xx is a definite failure only when its body says success / ok false explicitly and is no
   already-processed notice; a READ's 2xx never is (client cases: tests/test_tools_client.py). Reading a success as
   a failure would drop the row, say "아직 접수되지 않았어요" and let a repeat go out under a NEW idempotency key.
2. 409 IDEMPOTENCY_IN_PROGRESS ("the same key is still being processed") is uncertain:
   the row stays unknown with its key.
3. Soft confirm phrases ("진행해 주세요", "확정해 주세요", "네 확정이요", the cancel yes "네 취소해 주세요") answer ANY
   question. Without a row they reach the model (not T07); on a row they run only while the row's own prompt is
   the bot's last word - after a model answer given over the row the prompt is shown again. [확정] / "확정할게요"
   (strict) run the row even after a model answer. The system prompt asks the model to call the WRITE tool instead
   of asking "진행할까요?" first (the user would confirm twice).
4. A re-check (unknown row) refused for certain may be refused BECAUSE the first attempt landed: no "아직 접수되지
   않았어요", the outcome stays unknown, and the same request asked again is re-checked with the ORIGINAL key.
"""
from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from trusted_action_agent.agent import prompts
from trusted_action_agent.agent.confirm import STRICT_CONFIRM_WORDS, ConfirmationFlow
from trusted_action_agent.guard.output_guard import OutputGuard
from trusted_action_agent.interfaces import (
    CONFIRM_WORDS,
    GENERIC_TOOL_NAME,
    QR_CANCEL,
    QR_CONFIRM,
    QR_HOME,
    ActionContext,
    ActionResult,
    AgentSettings,
    GuardSettings,
    ResolvedCall,
    ToolCall,
    ToolsSettings,
)
from trusted_action_agent.tools.http_client import ActionClient
from tests.test_agent_handler import (  # noqa: F401 - fake_templates / rig: fixtures used by name
    DEFAULT_RESULTS,
    MENU,
    USER,
    Rig,
    _propose_order,
    _text_response,
    _tool_response,
    fake_templates,
    rig,
)

ABORT = "그만두기"  # interfaces.QR_ABORT
STRICT = ["확정", "[확정]", "확정!", "주문 확정", "주문확정", "네 확정", "네, 확정", "확정합니다", "확정할게요"]
SOFT = ["확정해 주세요", "확정해주세요", "네 확정해 주세요", "확정이요", "네 확정이요", "확정 부탁드려요", "진행해 주세요",
        "진행해주세요", "네 진행해 주세요", "진행할게요", "네, 진행할게요", "진행합니다"]
MODEL_QUESTION = "3박스면 108,000원이에요. 3박스로 바꿔서 진행할까요?"


def _is_strict(text: str) -> bool:
    return ConfirmationFlow.is_strict_confirm(text)


async def _answer_over_the_row(rig: Rig, question: str = MODEL_QUESTION) -> Any:
    """A pending createOrder(quote Q-test01) row, then a model answer (its own question, no WRITE call) over it."""
    await _propose_order(rig)
    first = await rig.pending()
    assert first is not None and first.args["quote_id"] == "Q-test01"
    rig.provider.enqueue(_text_response(question))
    mid = await rig.say("3박스로 바꾸면 얼마예요?")
    assert mid.stage == "answer", mid
    still = await rig.pending()
    assert still is not None and still.nonce == first.nonce  # the 1-box row is still the live row
    return first


async def _outcomes(rig: Rig) -> list[str]:
    return [r.status for r in await rig.store.recent_actions(USER, limit=10)]


# ---------------------------------------------------------------------------------------------
# 3. soft vs strict confirm words
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", STRICT)
def test_strict_confirm_words(text: str) -> None:
    assert ConfirmationFlow.interpret(text) == "confirm" and _is_strict(text) is True


@pytest.mark.parametrize("text", [*SOFT, "네 취소해 주세요", "네", "진행", "확정 말고 수량 바꿔 주세요"])
def test_soft_phrases_and_other_texts_are_not_strict(text: str) -> None:
    assert _is_strict(text) is False
    if text in SOFT:
        assert ConfirmationFlow.interpret(text) == "confirm"


def test_strict_words_are_the_explicit_confirm_words() -> None:
    strict = STRICT_CONFIRM_WORDS
    assert strict == {"확정", "주문 확정", "네 확정", "확정합니다", "확정할게요"} and strict <= CONFIRM_WORDS
    assert all(not _is_strict(w) for w in CONFIRM_WORDS - strict)


@pytest.mark.parametrize("reply", ["네 진행해 주세요", "진행할게요", "진행해주세요", "네, 진행할게요", "확정해 주세요",
                                   "네 확정해 주세요"])
async def test_yes_to_a_later_model_question_must_not_run_the_old_row(rig: Rig, reply: str) -> None:
    """"3박스로 바꿔서 진행할까요?" -> "네 진행해 주세요" answers the model's question: it never runs the stale 1-box row."""
    first = await _answer_over_the_row(rig)
    llm_calls = len(rig.provider.calls)
    out = await rig.say(reply)  # "yes" to the MODEL's question, not to the 1-box card
    assert rig.actions.calls_to("createOrder") == [], f"{reply!r} executed the stale 1-box row ({out.stage})"
    # the row's own prompt comes back (no LLM call, nothing runs, the row and its key stay)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.plan.template_id == "T06"
    assert "Q-test01" in out.plan.text and out.plan.quick_replies == [QR_CONFIRM, QR_CANCEL]
    assert len(rig.provider.calls) == llm_calls
    row = await rig.pending()
    assert row is not None and (row.nonce, row.status, row.idempotency_key) == (first.nonce, "pending",
                                                                              first.idempotency_key)
    assert (await rig.history())[-2:] == [("user", reply), ("assistant", out.plan.text)]


@pytest.mark.parametrize("reply", ["네 진행해 주세요", "진행할게요", "확정해 주세요", "네 확정이요"])
async def test_yes_to_a_model_question_without_a_row_reaches_the_model(rig: Rig, reply: str) -> None:
    """The model summarised and asked before calling the WRITE tool: the yes goes to the model, not to T07."""
    rig.provider.enqueue(_text_response("복사용지 A4 1박스는 24,000원이에요. 이대로 주문 진행할까요?"))
    first = await rig.say("복사용지 한 박스 주문하고 싶어요")
    assert first.stage == "answer" and await rig.pending() is None
    llm_calls = len(rig.provider.calls)
    out = await rig.say(reply)
    assert out.plan is not None and out.plan.template_id != "T07", f"{reply!r} got T07 instead of the model"
    assert out.stage == "answer" and len(rig.provider.calls) == llm_calls + 1
    assert rig.last_user_turn().startswith(reply)
    assert rig.actions.calls_to("createOrder") == []


async def test_soft_yes_without_a_row_lets_the_model_propose_then_the_next_yes_runs_once(rig: Rig) -> None:
    rig.provider.enqueue(_text_response("견적 Q-test01은 28,000원이에요. 이대로 주문 진행할까요?"))
    assert (await rig.say("복사용지 견적 받아 주세요")).stage == "answer"
    rig.provider.enqueue(_tool_response([ToolCall("w-1", "createOrder", {"quote_id": "Q-test01"})]))
    card = await rig.say("네 진행해 주세요")  # the model proposes the WRITE: the card, nothing runs yet
    assert card.stage == "confirm_prompt" and rig.actions.calls_to("createOrder") == []
    row = await rig.pending()
    assert row is not None and row.status == "pending"
    done = await rig.say("네 진행해 주세요")  # the card is the last word now: the soft yes runs it
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    (_, args, ctx), = rig.actions.calls_to("createOrder")
    assert args == row.args and ctx.idempotency_key == row.idempotency_key


@pytest.mark.parametrize("tool_names", [["reserveSeat", "listSeats"], [GENERIC_TOOL_NAME]])
def test_system_prompt_says_to_call_the_write_tool_instead_of_asking_first(tool_names: list[str]) -> None:
    """The handler copes with a model that asks "진행할까요?" before the WRITE call (above), but the user then
    confirms twice: the yes, then T06. The system prompt says to call the WRITE tool once the values are known
    (the system asks after the call) and to ask in words only for a value the user has not decided. The text
    written with the call sits above T06, so it states checked facts only: no "진행할게요" promise and no
    confirmation question of its own."""
    guard_settings = GuardSettings(canary="CANARY-TEST-7Q2")
    builder = prompts.SystemPromptBuilder(AgentSettings(), guard_settings)
    prompt = builder.build(tool_names=tool_names, domain_rules="- 당일 좌석만 예약할 수 있다.")
    tools = prompt.split("## 도구 사용\n", 1)[1].split("\n## ", 1)[0]
    lines = tools.splitlines()
    call = next(line for line in lines if "WRITE 도구를 바로 한 번 호출" in line)
    assert call.startswith("- 필요한 값이 모이면 '진행할까요?'처럼 먼저 묻지 말고 ")
    assert (" 함께 쓰는 글은 확인한 사실 한 문장까지만 쓰고 '진행할게요' 같은 약속이나 확인 질문은 쓰지 않는다. "
            in call)
    assert call.endswith(" 진행 여부는 호출 뒤 시스템이 따로 묻는다.")
    user = builder.scenario.user_noun
    assert f"- {user}이 정할 값이 빠졌거나 분명하지 않으면 짐작해 넣지 말고 먼저 묻는다." in lines
    # an ordinary lead above the confirmation or a question for a missing value is no prompt leak
    guard = OutputGuard(guard_settings, system_prompt=builder.leak_reference(tool_names=tool_names),
                        tool_names=tool_names, template_texts=[])
    for answer in ("A2 좌석 예약을 준비했어요. 아래 내용을 확인해 주세요.",
                   "예약하실 좌석이 정해지지 않았어요. 어느 좌석으로 할지 알려 주세요.",
                   "필요한 값이 모이면 바로 진행해 드릴게요. 진행 여부는 아래 버튼으로 골라 주세요.",
                   "A2 좌석은 지금 비어 있어요.",
                   "확인한 내용은 A2 좌석, 오늘 22시까지예요."):
        assert guard.filter(answer).reason != "prompt_leak", answer


@pytest.mark.parametrize("word", ["확정", "확정할게요", "[확정]"])
async def test_strict_word_after_a_model_answer_still_runs_the_row(rig: Rig, word: str) -> None:
    first = await _answer_over_the_row(rig)
    done = await rig.say(word)
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    (_, args, ctx), = rig.actions.calls_to("createOrder")
    assert args == first.args and ctx.idempotency_key == first.idempotency_key


@pytest.mark.parametrize("reshow", ["진행해 주세요", "네"])
async def test_soft_phrase_runs_once_the_prompt_is_shown_again(rig: Rig, reshow: str) -> None:
    first = await _answer_over_the_row(rig)
    again = await rig.say(reshow)  # the row's prompt again (soft phrase or plain yes): the last word again
    assert again.stage == "confirm_prompt" and rig.actions.calls_to("createOrder") == []
    done = await rig.say("확정해 주세요")
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    assert [c[2].idempotency_key for c in rig.actions.calls_to("createOrder")] == [first.idempotency_key]


async def test_soft_phrase_right_after_the_prompt_still_runs(rig: Rig) -> None:
    await _propose_order(rig)
    done = await rig.say("네 진행해 주세요")
    assert done.stage == "confirm_executed" and len(rig.actions.calls_to("createOrder")) == 1


async def test_a_new_proposal_after_a_model_answer_takes_a_soft_phrase_at_once(rig: Rig) -> None:
    await _answer_over_the_row(rig)
    card = await rig.say("주문 취소해 주세요")  # the model proposes another WRITE: it replaces the old row
    assert card.stage == "confirm_prompt"
    row = await rig.pending()
    assert row is not None and row.endpoint_id == "cancelOrder"
    done = await rig.say("진행해 주세요")
    assert done.stage == "confirm_executed"
    assert len(rig.actions.calls_to("cancelOrder")) == 1 and rig.actions.calls_to("createOrder") == []


async def test_soft_phrase_after_an_expired_row_says_it_expired(rig: Rig) -> None:
    await _propose_order(rig)
    rig.clock_ts.now += 601.0
    out = await rig.say("진행해 주세요")
    assert out.plan is not None and out.plan.template_id == "confirm_expired" and out.llm_calls == 0
    assert rig.actions.calls_to("createOrder") == []


async def _propose_cancel(rig: Rig) -> Any:
    out = await rig.say("주문 취소해 주세요")  # FakeRule -> cancelOrder(DEMO-20300101-0001, 고객 요청)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.plan.quick_replies == [QR_CONFIRM, ABORT]
    pending = await rig.pending()
    assert pending is not None and pending.endpoint_id == "cancelOrder" and pending.status == "pending"
    return pending


async def test_cancel_yes_after_a_model_answer_shows_the_prompt_again(rig: Rig) -> None:
    """"네 취소해 주세요" is soft too: it ran a cancellation the model's later question was about."""
    first = await _propose_cancel(rig)
    rig.provider.enqueue(_text_response("환불은 3영업일 안에 돼요. 다른 주문도 취소할까요?"))
    assert (await rig.say("환불은 언제 돼요?")).stage == "answer"
    out = await rig.say("네 취소해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.template_id == "T06" and out.plan.quick_replies == [QR_CONFIRM, ABORT]
    assert rig.actions.calls_to("cancelOrder") == []
    done = await rig.say("네 취소해 주세요")  # the prompt is the last word again: the cancel yes runs it once
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    (_, args, ctx), = rig.actions.calls_to("cancelOrder")
    assert args == first.args and ctx.idempotency_key == first.idempotency_key


async def test_soft_phrase_on_an_unknown_row(rig: Rig) -> None:
    """Right after the unknown prompt a soft phrase re-checks; after a model answer over the unknown row
    it shows confirm_unknown_pending instead of re-sending."""
    await _propose_order(rig)
    first = await rig.pending()
    rig.actions.queue("createOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    assert (await rig.say("주문 어떻게 됐어요?")).stage == "answer"  # a model answer over the unknown row
    out = await rig.say("진행해 주세요")
    assert out.stage == "confirm_prompt" and out.plan is not None and out.plan.template_id == "confirm_unknown_pending"
    assert out.plan.quick_replies == [QR_CONFIRM, QR_CANCEL, QR_HOME] and out.llm_calls == 0
    assert len(rig.actions.calls_to("createOrder")) == 1  # nothing re-sent
    done = await rig.say("진행해 주세요")  # the unknown prompt is the last word: the re-check runs (same key)
    assert done.stage == "confirm_executed" and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD)
    assert [c[2].idempotency_key for c in rig.actions.calls_to("createOrder")] == [first.idempotency_key] * 2


async def test_soft_phrase_right_after_the_unknown_prompt_rechecks(rig: Rig) -> None:
    await _propose_order(rig)
    first = await rig.pending()
    rig.actions.queue("createOrder", ActionResult(ok=False, status=502, data=None, error_code="http_502"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    done = await rig.say("네 확정해 주세요")
    assert done.stage == "confirm_executed" and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD)
    assert [c[2].idempotency_key for c in rig.actions.calls_to("createOrder")] == [first.idempotency_key] * 2


# ---------------------------------------------------------------------------------------------
# 4. a re-check refused for certain after an unknown first attempt
# ---------------------------------------------------------------------------------------------


async def test_recheck_refusal_after_unknown_then_same_request_gets_a_new_key(rig: Rig) -> None:
    """The identical request is re-checked with K1, never sent under a new key."""
    await _propose_order(rig)
    first = await rig.pending()
    # 1st attempt: the server created the order, then answered 500 -> unknown (same key K1 kept)
    rig.actions.queue("createOrder", ActionResult(ok=False, status=500, data=None, error_code="http_500"))
    unknown = await rig.say("확정")
    assert unknown.plan is not None and unknown.plan.template_id == "confirm_unknown"
    # re-check with K1: a server without idempotency refuses BECAUSE the first call consumed the quote
    rig.actions.queue("createOrder", ActionResult(ok=False, status=404, data=None, error_code="NOT_FOUND",
                                                  error_message="견적을 찾을 수 없습니다"))
    refused = await rig.say("확정")
    assert refused.stage == "confirm_executed" and refused.error == "NOT_FOUND" and refused.plan is not None
    assert refused.plan.template_id == "confirm_unknown", "a re-check refusal reported as 'not received'"
    assert f"advice={prompts.UNCERTAIN_HINT}" in refused.plan.text
    assert f"reason={prompts.failure_reason('NOT_FOUND')}" in refused.plan.text
    assert refused.plan.quick_replies == MENU  # nothing left to press: the row is gone
    assert await rig.pending() is None
    assert await _outcomes(rig) == ["unknown", "unknown"]  # newest first: still 결과 불명
    # the customer asks for the same thing again -> the identical createOrder(quote Q-test01) is proposed
    again = await rig.say("복사용지 주문해 주세요")
    assert again.stage == "confirm_prompt" and again.error == "duplicate_of_unknown"
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.error is None
    keys = [c[2].idempotency_key for c in rig.actions.calls_to("createOrder")]
    assert keys == [first.idempotency_key] * 3  # [K1, K1, K1]


async def test_first_attempt_refusal_still_says_not_received(rig: Rig) -> None:
    await _propose_order(rig)
    rig.actions.queue("createOrder", ActionResult(ok=False, status=404, data=None, error_code="NOT_FOUND"))
    out = await rig.say("확정")
    assert out.plan is not None and out.plan.template_id == "confirm_executed_fail"
    assert await rig.pending() is None and await _outcomes(rig) == ["failed"]


# ---------------------------------------------------------------------------------------------
# 2. 409 IDEMPOTENCY_IN_PROGRESS is uncertain
# ---------------------------------------------------------------------------------------------

IN_PROGRESS_409 = ActionResult(ok=False, status=409, data=None, error_code="IDEMPOTENCY_IN_PROGRESS",
                               error_message="같은 요청을 처리하고 있어요. 잠시 후 같은 키로 다시 확인해 주세요")


async def test_idempotency_in_progress_keeps_the_row_unknown_with_its_key(rig: Rig) -> None:
    await _propose_order(rig)
    first = await rig.pending()
    rig.actions.queue("createOrder", dataclasses.replace(IN_PROGRESS_409))
    out = await rig.say("확정")
    assert out.plan is not None and out.plan.template_id == "confirm_unknown"
    assert out.plan.quick_replies == [QR_CONFIRM, QR_CANCEL, QR_HOME]
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    assert await _outcomes(rig) == ["unknown"]
    # the re-check is still in progress: the row stays unknown (not deleted), [확정] can ask once more
    rig.actions.queue("createOrder", dataclasses.replace(IN_PROGRESS_409))
    again = await rig.say("확정")
    assert again.plan is not None and again.plan.template_id == "confirm_unknown"
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD)
    assert [c[2].idempotency_key for c in rig.actions.calls_to("createOrder")] == [first.idempotency_key] * 3


# ---------------------------------------------------------------------------------------------
# 1. handler + the real ActionClient: 2xx bodies
# ---------------------------------------------------------------------------------------------


Bridge = Callable[..., list[str]]


@pytest.fixture
async def bridge(rig: Rig) -> AsyncIterator[Bridge]:
    """``bridge(replies[, endpoint_id])``: READs keep using the fake action client, createOrder (or ``endpoint_id``)
    goes through the real ActionClient to a server answering ``replies`` in turn (the last one repeats). Returns the
    idempotency keys it saw."""
    clients: list[httpx.AsyncClient] = []

    def install(replies: list[httpx.Response], endpoint_id: str = "createOrder") -> list[str]:
        keys: list[str] = []

        def server(request: httpx.Request) -> httpx.Response:
            keys.append(request.headers.get("idempotency-key", ""))
            return replies[min(len(keys), len(replies)) - 1]

        clients.append(httpx.AsyncClient(transport=httpx.MockTransport(server)))
        real = ActionClient(ToolsSettings(base_url="http://localhost"), clients[-1])
        fake = rig.actions

        class _Bridge:
            async def execute(self, resolved: ResolvedCall, ctx: ActionContext) -> Any:
                if resolved.endpoint.id == endpoint_id:
                    fake.calls.append((resolved.endpoint.id, dict(resolved.args), ctx))
                    return await real.execute(resolved, ctx)
                return await fake.execute(resolved, ctx)

        rig.handler.action_client = _Bridge()  # type: ignore[assignment]
        return keys

    yield install
    for client in clients:
        await client.aclose()


@pytest.mark.parametrize("body", [
    {"code": "SUCCESS_001", "message": "주문 접수"},
    {"code": "ORDER_PLACED", "message": "주문을 접수했습니다"},
    {"code": "S0000", "message": "주문이 완료되었습니다. 당일 취소는 불가합니다."},
    {"code": 1, "message": "주문 접수됨"},
    {"order_id": "DEMO-1", "status": "CONFIRMED", "error": "N"},
])
async def test_success_envelope_is_announced_as_done_not_as_not_received(rig: Rig, bridge: Bridge, body: Any) -> None:
    """Read as a failure, a success envelope would tell the customer "아직 접수되지 않았어요" while the order exists,
    log the outcome as failed and lift the same-request guard (a repeat under a NEW key)."""
    keys = bridge([httpx.Response(200, json=body)])
    await _propose_order(rig)
    first = await rig.say("확정")
    assert first.stage == "confirm_executed" and first.error is None and first.plan is not None
    assert first.plan.text.startswith("✅") and await _outcomes(rig) == ["done"] and len(keys) == 1


async def test_body_5xx_after_confirm_keeps_the_row_unknown(rig: Rig, bridge: Bridge) -> None:
    keys = bridge([httpx.Response(200, json={"success": False, "code": 500, "message": "서버 오류"}),
                   httpx.Response(200, json=DEFAULT_RESULTS["createOrder"].data)])
    await _propose_order(rig)
    first = await rig.pending()
    out = await rig.say("확정")
    assert out.error == "http_500" and out.plan is not None and out.plan.template_id == "confirm_unknown"
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.error is None
    assert keys == [first.idempotency_key] * 2


async def test_recheck_answered_already_processed_with_success_false_is_done(rig: Rig, bridge: Bridge) -> None:
    keys = bridge([httpx.Response(504, json={"error": {"code": "GATEWAY_TIMEOUT"}}),
                   httpx.Response(200, json={"success": False, "code": "ALREADY_PROCESSED",
                                             "message": "이미 처리된 요청입니다"})])
    await _propose_order(rig)
    first = await rig.pending()
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.error is None and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD) and "아직 접수되지 않았어요" not in done.plan.text
    assert await rig.pending() is None and await _outcomes(rig) == ["done", "unknown"]
    assert keys == [first.idempotency_key] * 2


@pytest.mark.parametrize("body", [
    {"type": "https://api.example.com/errors/idempotency-in-progress", "title": "Request in progress", "status": 409},
    {"error": {"code": "idempotency_in_progress", "message": "processing"}},
])
async def test_in_progress_spellings_keep_the_unknown_row_for_another_recheck(rig: Rig, bridge: Bridge,
                                                                             body: Any) -> None:
    """Decision 2 compared the code exactly: an RFC 7807 problem whose only code is its type URI
    ("idempotency-in-progress") or a lower-case code was a definite refusal, so the re-check deleted the row."""
    keys = bridge([httpx.Response(504, json={"error": {"code": "GATEWAY_TIMEOUT"}}), httpx.Response(409, json=body),
                   httpx.Response(200, json=DEFAULT_RESULTS["createOrder"].data)])
    await _propose_order(rig)
    first = await rig.pending()
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    again = await rig.say("확정")  # the re-check is still being processed on the server
    assert again.plan is not None and again.plan.template_id == "confirm_unknown"
    assert again.plan.quick_replies == [QR_CONFIRM, QR_CANCEL, QR_HOME]  # [확정] can ask once more
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    done = await rig.say("확정")
    assert done.stage == "confirm_executed" and done.plan is not None
    assert done.plan.text.startswith(prompts.RECHECK_LEAD)
    assert keys == [first.idempotency_key] * 3


async def test_timeout_code_in_a_200_failure_body_keeps_the_row_unknown(rig: Rig, bridge: Bridge) -> None:
    """200 {"success": false, "code": "TIMEOUT"} said "아직 접수되지 않았어요" next to the reason
    "결과를 확인하지 못했어요" and deleted the row (a repeat would go out under a new key)."""
    keys = bridge([httpx.Response(200, json={"success": False, "code": "TIMEOUT", "message": "처리 시간 초과"})])
    await _propose_order(rig)
    first = await rig.pending()
    out = await rig.say("확정")
    assert out.error == "TIMEOUT" and out.plan is not None and out.plan.template_id == "confirm_unknown"
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and row.idempotency_key == first.idempotency_key
    assert await _outcomes(rig) == ["unknown"] and keys == [first.idempotency_key]


@pytest.mark.parametrize(("endpoint_id", "body"), [
    ("cancelOrder", {"success": False, "message": "주문이 이미 처리되었습니다. 취소할 수 없습니다"}),
    ("createOrder", {"success": False, "message": "이미 접수가 마감되었습니다"}),
])
async def test_refusal_sharing_replay_words_is_no_success(rig: Rig, bridge: Bridge, endpoint_id: str,
                                                          body: Any) -> None:
    """A refusal that shares words with a replay notice ("이미 처리", "이미 ... 마감") is a definite failure: no
    "✅" result while the order still ships or although registration was closed."""
    keys = bridge([httpx.Response(200, json=body)], endpoint_id)
    await (_propose_cancel(rig) if endpoint_id == "cancelOrder" else _propose_order(rig))
    first = await rig.pending()
    out = await rig.say("확정")
    assert out.plan is not None and out.plan.template_id == "confirm_executed_fail", out.plan
    assert "✅" not in out.plan.text and out.error == "FAILED"
    assert await rig.pending() is None and await _outcomes(rig) == ["failed"] and keys == [first.idempotency_key]


# ---------------------------------------------------------------------------------------------
# integration: real templates + real output guard + the library action server (replay shapes)
# ---------------------------------------------------------------------------------------------

REPLAYS = {
    "200 bare DUPLICATE": (200, {"code": "DUPLICATE", "message": "이미 처리된 요청입니다"}),
    "200 success:false ALREADY_PROCESSED": (200, {"success": False, "code": "ALREADY_PROCESSED",
                                                  "message": "이미 처리된 요청입니다"}),
    "200 success:false status 409 중복 요청": (200, {"success": False, "status": 409, "message": "중복 요청"}),
    "200 error DUPLICATE_REQUEST": (200, {"error": "DUPLICATE_REQUEST", "message": "이미 처리된 요청입니다"}),
    "409 error DUPLICATE_REQUEST": (409, {"error": {"code": "DUPLICATE_REQUEST", "message": "이미 처리된 요청입니다"}}),
    "409 problem IDEMPOTENCY_IN_PROGRESS": (409, {
        "type": "urn:main:error:idempotency-in-progress", "title": "같은 요청 처리 중", "status": 409,
        "detail": "같은 요청을 처리하고 있어요. 잠시 후 같은 키로 다시 확인해 주세요", "code": "IDEMPOTENCY_IN_PROGRESS",
        "request_id": "req_1a2b3c4d5e", "instance": "/api/v1/orders"}),
}


@pytest.mark.integration
@pytest.mark.parametrize("name", list(REPLAYS))
async def test_recheck_replay_shapes_never_say_not_received(name: str) -> None:
    from scripts import HarnessOptions, LocalBot

    status, body = REPLAYS[name]
    bot = await LocalBot.create(HarnessOptions())
    handler = bot.runtime.handler
    original = handler.action_client.http
    keys_seen: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or request.url.path != "/reservations":
            return await original.send(request)
        key = request.headers["Idempotency-Key"]
        keys_seen.append(key)
        if len(keys_seen) > 1:
            return httpx.Response(status, json=body)
        response = await original.send(request)
        assert response.status_code == 200
        raise httpx.ReadTimeout("reply lost after commit", request=request)

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            handler.action_client.http = client
            assert (await bot.send("reader", "A1 좌석 예약")).stage == "confirm_prompt"
            assert (await bot.send("reader", "확정")).outcome.error == "timeout"
            recheck = await bot.send("reader", "확정")
            assert "아직 접수되지 않았어요" not in " ".join(recheck.texts)
            assert keys_seen == [keys_seen[0]] * 2
            assert list(bot.mock.raw_app.state.library.seats) == ["A1"]
            if status == 200:
                assert recheck.stage == "confirm_executed"
                assert prompts.RECHECK_LEAD in " ".join(recheck.texts)
            else:
                assert recheck.template_id == "confirm_unknown"
    finally:
        handler.action_client.http = original
        await bot.close()
