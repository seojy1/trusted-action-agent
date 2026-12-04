"""A question typed without "?" while a cancellation waits for [확정] goes to the model.

On a cancel-type confirmation a short message with 취소 is asked again without an LLM call ("취소할게요": go ahead,
or stop? see tests/test_cancel_word.py). A question is not: a question word, an if-clause ("취소하면 ...", "취소되면 ...",
but not "취소하면 돼요" / "취소하면 좋겠어요", which ask for it) or "되나" marks one (agent/confirm.py
``is_ambiguous_cancel``), so "취소하면 환불은 언제 돼요" or "취소 수수료 얼마예요" is answered by the model with the
pending reminder, nothing runs and the row stays. Bare and command forms are asked again, and ``is_cancel_yes`` never
takes a question for a yes.
"""
from __future__ import annotations

import pytest

from trusted_action_agent.agent import prompts
from trusted_action_agent.agent.confirm import AMBIGUOUS_CANCEL_MAX_CHARS, ConfirmationFlow
from trusted_action_agent.interfaces import QR_CANCEL, QR_CONFIRM, ActionResult
from tests.test_agent_handler import (  # noqa: F401 - fake_templates / rig: fixtures used by name
    Rig,
    fake_templates,
    rig,
)
from tests.test_cancel_word import ABORT, _propose_cancel

#: questions: answered by the model, not asked again
CANCEL_QUESTIONS = ["취소하면 환불은 언제 돼요", "취소 수수료 얼마예요", "취소하면 어떻게 돼요", "취소 왜 안 돼요"]
MORE_QUESTIONS = [
    "취소되나", "취소 되나", "취소 몇 시까지 돼요", "취소는 어디서 해요", "취소하면 뭐가 달라져요", "취소 무슨 뜻이에요",
    "취소 누가 해 줘요", "취소 어떡해요", "취소 무엇부터 해요", "취소되면 환불돼요", "지금 취소하면", "취소 안 하면요",
    "취소하면 쿠폰은 돌려받아요", "취소 언제까지예요", "취소 누구한테 말해요", "취소 수수료 궁금해요", "취소 수수료 알려 주세요",
    "취소하려면 뭘 해야 돼요", "어떤 게 취소돼요", "어느 주문이 취소돼요", "취소가 되면 연락 와요",
]
#: commands: asked again (go ahead or stop?)
COMMANDS = [
    "취소", "[취소]", "취소요", "취소할게요", "취소합니다", "취소해 주세요", "취소해줘", "주문 취소할게요", "주문 취소해 주세요",
    "방금 주문한 거 취소해 주세요", "그냥 취소해 주세요", "취소 부탁해요", "취소 진행해 주세요", "취소하고 싶어요",
    "취소 안 할래요", "취소하면 돼요", "취소하면 좋겠어요", "취소하면 감사하겠습니다", "취소해 주시면 돼요",
    "가능하면 취소해 주세요", "되면 취소해 주세요", "네 취소해 주세요", "아니 취소",
]

#: if-clauses followed only by a request ("취소하면 될 것 같아요"; "취소 안 하면 되겠어요" = stop): commands, asked again
IF_CLAUSE_COMMANDS = [
    "취소 가능하면 해 주세요", "취소 가능하면 해줘", "취소 가능하면 부탁드려요", "취소 가능하면 부탁해요",
    "취소 가능하면 진행해 주세요", "취소 가능하면 처리해 주세요", "취소 되면 해 주세요", "취소 가능하면 할게요",
    "취소하면 되겠어요", "취소하면 될 것 같아요", "취소하면 될듯", "취소하면 좋겠는데요", "취소하면 좋을 것 같아요",
    "취소하면 되겠네요", "취소 안 하면 되겠어요", "취소 안 하면 될 것 같아요",
]


def _ambiguous(text: str) -> bool:
    return ConfirmationFlow.is_ambiguous_cancel(text)


def _short(text: str) -> bool:
    """within the length limit, so only the question test can tell it from a command"""
    squashed = "".join(ch for ch in text if ch.isalnum())
    return len(squashed) <= AMBIGUOUS_CANCEL_MAX_CHARS and QR_CANCEL in squashed


# ---------------------------------------------------------------------------------------------
# words (pure)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", CANCEL_QUESTIONS + MORE_QUESTIONS)
def test_questions_without_a_question_mark_are_not_ambiguous(text: str) -> None:
    assert _short(text), text  # within the limit: only the question test keeps it from the re-ask
    assert _ambiguous(text) is False


@pytest.mark.parametrize("text", COMMANDS)
def test_bare_and_command_forms_are_ambiguous(text: str) -> None:
    assert _ambiguous(text) is True


@pytest.mark.parametrize("text", IF_CLAUSE_COMMANDS)
def test_if_clause_with_only_a_request_after_it_is_ambiguous(text: str) -> None:
    assert _short(text), text  # within the limit: only the question test decides
    assert _ambiguous(text) is True
    assert ConfirmationFlow.is_cancel_yes(text) is False  # never a confirm


@pytest.mark.parametrize("text", ["네 취소해 주세요", "응 취소해", "예, 취소합니다.", "네 그냥 취소해 주세요"])
def test_cancel_yes_phrases(text: str) -> None:
    assert ConfirmationFlow.is_cancel_yes(text) is True


@pytest.mark.parametrize("text", [*CANCEL_QUESTIONS, "네 취소하면 언제 돼요", "네 취소 왜 안 돼요", "네 취소되나"])
def test_questions_are_no_cancel_yes(text: str) -> None:
    assert ConfirmationFlow.is_cancel_yes(text) is False


def test_question_words_inside_longer_or_numbered_messages_are_not_ambiguous() -> None:  # over the limit anyway
    for text in ("DEMO-20300101-0001 취소하면 언제 환불돼요", "취소하면 환불은 언제 되나요?", "주문한 복사용지 취소하면 환불은 언제쯤 되는지"):
        assert _ambiguous(text) is False


# ---------------------------------------------------------------------------------------------
# handler (fake LLM, fake templates)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", CANCEL_QUESTIONS)
async def test_question_on_a_cancel_row_is_answered_by_the_model_and_keeps_the_row(rig: Rig, text: str) -> None:
    first = await _propose_cancel(rig)
    out = await rig.say(text)
    assert out.stage == "answer" and out.plan is not None and out.llm_calls == 1, out
    assert not out.plan.text.startswith(prompts.CANCEL_WORD_AMBIGUOUS)
    turn = rig.last_user_turn()  # the question + the pending reminder, which names '그만두기'
    assert turn.startswith(f"{text}\n\n[시스템 알림] 고객에게 확인을 요청한 작업이 아직 대기 중이다")
    assert "주문 DEMO-20300101-0001 취소할까요?" in turn and "그만두려면 '그만두기'라고 보내 달라고" in turn
    assert out.plan.quick_replies[:2] == [QR_CONFIRM, ABORT]
    assert rig.actions.calls_to("cancelOrder") == []  # nothing ran
    row = await rig.pending()
    assert row is not None and (row.nonce, row.status, row.idempotency_key) == (first.nonce, "pending",
                                                                              first.idempotency_key)
    done = await rig.say("확정")  # [확정] still runs the cancellation, once, with the proposal's key
    assert done.stage == "confirm_executed" and done.llm_calls == 0
    (_, args, ctx), = rig.actions.calls_to("cancelOrder")
    assert args == first.args and ctx.idempotency_key == first.idempotency_key


async def test_question_on_an_unknown_cancel_row_goes_to_the_model_too(rig: Rig) -> None:
    await _propose_cancel(rig)
    rig.actions.queue("cancelOrder", ActionResult(ok=False, status=None, data=None, error_code="timeout"))
    assert (await rig.say("확정")).plan.template_id == "confirm_unknown"  # type: ignore[union-attr]
    out = await rig.say("취소하면 어떻게 돼요")
    assert out.stage == "answer" and out.llm_calls == 1
    assert prompts.UNKNOWN_REMINDER.split("{user}")[0] in rig.last_user_turn()
    row = await rig.pending()
    assert row is not None and row.status == "unknown" and len(rig.actions.calls_to("cancelOrder")) == 1


@pytest.mark.parametrize("text", ["취소", "취소할게요", "주문 취소해 주세요", "취소하면 돼요", "취소 가능하면 해 주세요",
                                  "취소하면 될 것 같아요", "취소 안 하면 되겠어요"])
async def test_command_on_a_cancel_row_is_asked_again(rig: Rig, text: str) -> None:  # if-clause commands too
    await _propose_cancel(rig)
    llm_calls = len(rig.provider.calls)
    out = await rig.say(text)
    assert out.stage == "confirm_prompt" and out.plan is not None and out.llm_calls == 0
    assert out.plan.text.startswith(prompts.CANCEL_WORD_AMBIGUOUS + "\n\n")
    assert len(rig.provider.calls) == llm_calls and rig.actions.calls_to("cancelOrder") == []
