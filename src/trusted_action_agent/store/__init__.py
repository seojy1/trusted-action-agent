"""SQLite WAL persistence.

``SQLiteStore`` implements ``interfaces.Store`` (users, text-only history, pending confirmation,
processed event ids, counters, metric records). See ``sqlite_store`` for the design rules.
"""
from trusted_action_agent.store.sqlite_store import RECORDS_TTL_S, SQLiteStore

__all__ = ["RECORDS_TTL_S", "SQLiteStore"]
