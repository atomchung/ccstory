"""Rollout forms that current Codex versions write: ``.jsonl.zst`` and user items."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ccstory.providers.codex import CodexProvider
from ccstory.providers.rollout_files import open_rollout, rollout_stem
from ccstory.session_summarizer import _extract_excerpt

try:
    from compression.zstd import compress
except ImportError:
    from zstandard import compress

NOW = datetime(2026, 7, 22, 12, 0, tzinfo=timezone.utc)
WINDOW = {"w": (NOW - timedelta(days=1), NOW + timedelta(days=1))}
PARENT = "aaaaaaaa-0000-4000-8000-000000000001"
CHILD = "bbbbbbbb-0000-4000-8000-000000000002"


def _row(at: datetime, kind: str, **payload) -> dict:
    stamp = at.isoformat().replace("+00:00", "Z")
    return {"timestamp": stamp, "type": kind, "payload": payload}


def _tokens(at: datetime, total_input: int, total_output: int) -> dict:
    usage = {"input_tokens": total_input, "output_tokens": total_output}
    return _row(at, "event_msg", type="token_count", info={"total_token_usage": usage})


def _session(session_id: str, start: datetime, **meta) -> list[dict]:
    return [
        _row(start, "session_meta", id=session_id, session_id=session_id,
             cwd="/work/demo", **meta),
        _row(start, "turn_context", model="gpt-5.6-sol"),
        _row(start, "event_msg", type="user_message", message="fix the parser"),
        _row(start + timedelta(minutes=2), "response_item", type="message",
             role="assistant", content=[{"type": "output_text", "text": "parser fixed"}]),
        _tokens(start + timedelta(minutes=3), 100, 10),
    ]


def _write(home: Path, session_id: str, rows: list[dict], *, zst: bool) -> Path:
    root = home / ".codex" / "sessions" / "2026" / "07" / "22"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"rollout-2026-07-22T12-00-00-{session_id}.jsonl"
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    if zst:
        path = path.with_name(path.name + ".zst")
        data = compress(data)
    path.write_bytes(data)
    last = datetime.fromisoformat(rows[-1]["timestamp"].replace("Z", "+00:00"))
    os.utime(path, (int(last.timestamp()),) * 2)
    return path


def _facts(provider: CodexProvider) -> tuple:
    usage: dict = {"w": {}}
    turns = provider.collect_usage_for_windows(WINDOW, usage)
    sessions = provider.collect_sessions(*WINDOW["w"])
    snapshot = provider.collect_snapshot(WINDOW)
    evidence = provider.extract_window_evidence(sessions[0], *WINDOW["w"])
    for session in sessions + snapshot.sessions_by_window["w"]:
        session.path = None
    return (
        turns, usage, sessions, evidence, snapshot.sessions_by_window,
        snapshot.by_model_by_window, snapshot.metrics,
    )


def test_compressed_rollout_reports_the_same_facts_as_plain(tmp_home, tmp_path):
    rows = _session(PARENT, NOW)
    plain = _write(tmp_path / "plain", PARENT, rows, zst=False)
    packed = _write(tmp_path / "packed", PARENT, rows, zst=True)
    plain_provider = CodexProvider(tmp_path / "plain" / ".codex")
    packed_provider = CodexProvider(tmp_path / "packed" / ".codex")

    facts = _facts(packed_provider)

    assert facts == _facts(plain_provider)
    assert facts[1]["w"]["gpt-5.6-sol"].input_tokens == 100
    assert packed_provider.extract_excerpt(packed) == plain_provider.extract_excerpt(plain)
    assert "parser fixed" in _extract_excerpt(packed)[1]


def _as_item(row: dict) -> dict:
    """The same user turn in the event form current Codex versions write."""
    text = row["payload"]["message"]
    item = {"type": "UserMessage", "content": [{"type": "text", "text": text}]}
    return row | {"payload": {"type": "item_completed", "item": item}}


def test_current_user_event_form_reports_the_same_facts(tmp_home, tmp_path):
    legacy = _session(PARENT, NOW)
    current = legacy[:2] + [_as_item(legacy[2])] + legacy[3:]
    both = legacy[:3] + [_as_item(legacy[2])] + legacy[3:]
    facts = []
    for name, rows in (("legacy", legacy), ("current", current)):
        _write(tmp_path / name, PARENT, rows, zst=False)
        facts.append(_facts(CodexProvider(tmp_path / name / ".codex")))
    mixed = _write(tmp_path / "both", PARENT, both, zst=False)

    assert facts[0] == facts[1]
    assert facts[1][2][0].engaged
    assert facts[1][2][0].first_user_text == "fix the parser"
    assert CodexProvider().parse_session(mixed).user_msg_count == 1
    assert CodexProvider().extract_excerpt(mixed)[1].count("fix the parser") == 1


def test_non_user_items_are_not_user_turns(tmp_home):
    rows = _session(PARENT, NOW)
    item = {"type": "AgentMessage", "content": [{"type": "Text", "text": "working"}]}
    rows[2] = _row(NOW, "event_msg", type="item_completed", item=item)
    path = _write(tmp_home, PARENT, rows, zst=False)

    assert CodexProvider().parse_session(path).user_msg_count == 0


def test_session_id_resolves_to_the_compressed_file(tmp_home):
    path = _write(tmp_home, PARENT, _session(PARENT, NOW), zst=True)
    provider = CodexProvider()
    session = provider.parse_session(path)
    session.path = None

    assert provider.transcript_path(session) == path
    assert rollout_stem(path) == f"rollout-2026-07-22T12-00-00-{PARENT}"


def test_rollout_present_in_both_forms_counts_once(tmp_home):
    rows = _session(PARENT, NOW)
    plain = _write(tmp_home, PARENT, rows, zst=False)
    _write(tmp_home, PARENT, rows, zst=True)

    sessions = CodexProvider().collect_sessions(*WINDOW["w"])

    assert [s.path for s in sessions] == [plain]


def test_irrelevant_old_compressed_rollout_is_not_parsed(tmp_home, monkeypatch):
    old = _write(tmp_home, PARENT, _session(PARENT, NOW - timedelta(days=40)), zst=True)
    new = _write(tmp_home, CHILD, _session(CHILD, NOW), zst=True)
    parsed: list[Path] = []
    original = CodexProvider._parse_rollout_file

    def spy(self, path):
        parsed.append(path)
        return original(self, path)

    monkeypatch.setattr(CodexProvider, "_parse_rollout_file", spy)
    record = CodexProvider().collect_snapshot(WINDOW)

    assert parsed == [new]
    assert old.exists()
    assert record.metrics.sources_enumerated == 2
    assert record.metrics.record_inventory_complete


@pytest.mark.parametrize("link", ["parent_thread_id", "session_id"])
def test_old_compressed_ancestor_still_removes_copied_usage(tmp_home, link):
    """The child repeats 100 inherited tokens and adds 50 of its own."""
    old = NOW - timedelta(days=40)
    _write(tmp_home, PARENT, _session(PARENT, old), zst=True)
    child = _session(CHILD, NOW)
    child[0]["payload"][link] = PARENT
    child.append(_tokens(NOW + timedelta(minutes=5), 150, 15))
    _write(tmp_home, CHILD, child, zst=True)
    usage: dict = {"w": {}}

    turns = CodexProvider().collect_usage_for_windows(WINDOW, usage)

    assert turns == {"w": 1}
    assert usage["w"]["gpt-5.6-sol"].input_tokens == 50
    assert usage["w"]["gpt-5.6-sol"].output_tokens == 5


def test_every_zstd_frame_is_read(tmp_path):
    path = tmp_path / "rollout-x.jsonl.zst"
    path.write_bytes(compress(b'{"a": 1}\n') + compress(b'{"b": 2}\n'))

    with open_rollout(path) as handle:
        assert list(handle) == [b'{"a": 1}\n', b'{"b": 2}\n']


def test_damaged_compressed_rollout_is_flagged_and_skipped(tmp_home):
    damaged = _write(tmp_home, PARENT, _session(PARENT, NOW), zst=True)
    damaged.write_bytes(b"not zstd data")
    os.utime(damaged, (NOW.timestamp(),) * 2)
    _write(tmp_home, CHILD, _session(CHILD, NOW), zst=True)
    provider = CodexProvider()

    record = provider.collect_snapshot(WINDOW)

    assert [s.session_id for s in record.sessions_by_window["w"]] == [CHILD]
    assert not record.metrics.record_inventory_complete
    assert provider.extract_excerpt(damaged)[1] == ""
