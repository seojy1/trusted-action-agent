"""Kakao bot API adapters: events (parse), skill (SkillResponse builder), callback (reply client),
gateway (WebSocket client), webhook (FastAPI receiver).

Entry points (import from the submodules; this package init stays import-free on purpose so that
importing one adapter never drags in the others):
    events.parse_dispatch(frame, source=...)          -> KakaoEvent  (EventParseError on bad frames)
    skill.build_skill_response(ReplyPlan)             -> valid SkillResponse (<= 3 bubbles, <= 10 QR)
    skill.validate_skill_response(sr) / plain_fallback(sr) / strip_markdown(text)
    callback.KakaoCallbackClient(settings, http).send(token, sr, deadline=...) -> CallbackResult
"""
