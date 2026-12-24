"""OpenAI Codex session provider (``~/.codex/{sessions,archived_sessions}``).

Codex rollout transcripts are JSONL like Claude Code's, but nothing else
lines up:

  * every record is ``{"timestamp": ..., "type": ..., "payload": {...}}`` —
    the interesting bits live one level down under ``payload``;
  * the genuine user turn is an ``event_msg``: payload type
    ``item_completed`` holding a ``UserMessage`` item, or in older rollouts
    payload type ``user_message`` with the text under ``message``.
    The ``response_item`` user records carry the same text *plus* everything
    the harness injects (``<recommended_plugins>``, ``<environment_context>``,
    ``<skill>`` bodies, AGENTS.md), so reading those instead is how you end
    up summarizing a plugin list;
  * there is no project folder in the path — attribution comes from ``cwd``;
  * Codex compresses older rollouts in place to ``.jsonl.zst``.
"""

from __future__ import annotations

import glob
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from ..time_tracking import (
    GAP_CAP_SEC,
    SessionStat,
    WindowEvidence,
    _parse_ts,
    active_intervals_for_timestamps,
    clip_active_intervals,
    make_window_evidence,
)
from ..token_usage import ModelUsage
from .base import (
    BaseAgentProvider,
    ProviderRecord,
    SnapshotMetrics,
    _datetime_utc,
    _usage_windows_utc,
)
from .excerpts import (
    ASSISTANT_EVIDENCE_CHARS,
    build_excerpt,
    compact_evidence_text,
    include_message,
)
from .projects import encode_project_dir, worktree_origin
from .rollout_files import (
    COMPRESSED_SUFFIX,
    PLAIN_SUFFIX,
    is_compressed,
    open_rollout,
    rollout_stem,
)

# Besides user turns, the event whose timestamp counts as "the agent was
# working". Bookkeeping events (`token_count`, `task_started`, ...) are skipped
# so the gap-sum stays methodologically comparable with the Claude provider,
# which only samples user/assistant records.
_AGENT_MESSAGE_EVENT = "agent_message"

# How far a rollout's mtime may precede its last record. Compression keeps the
# original mtime, but not necessarily its sub-second part.
_MTIME_SLACK_SEC = 60

# Trailing session id in a `rollout-<iso-ts>-<session-id>` file stem.
_ROLLOUT_ID_RE = re.compile(
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$",
    re.IGNORECASE,
)


def is_subagent_meta(meta: dict) -> bool:
    """Is this rollout a subagent thread spawned by another session?

    Codex writes a spawned subagent its own rollout file, carrying a
    ``parent_thread_id`` and ``source: {"subagent": …}``. Its turns are already
    part of the parent session's wall clock, so counting it as a session of its
    own double-counts the work — the same reason the Claude provider skips
    ``subagents/`` paths. Measured on 532 real rollouts: 103 are subagent
    threads and 91 of those record a user turn, so the engagement filter does
    not catch them.
    """
    return bool(meta.get("parent_thread_id")) or "subagent" in str(meta.get("source"))


def _lineage_from_meta(
    meta: dict, path: Path,
) -> tuple[str, str | None, str | None]:
    """``(branch id, parent id, root thread id)`` of one rollout.

    A rollout without an id is its own branch, keyed by path.
    """
    branch_id, parent_id, root_thread_id = (
        value if isinstance(value, str) and value else None
        for value in (
            meta.get("id"), meta.get("parent_thread_id"), meta.get("session_id"),
        )
    )
    return branch_id or str(path), parent_id, root_thread_id


def _codex_text(content) -> str:
    """Flatten a Codex ``content`` value (str, or list of typed text parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


class _UserTurns:
    """Recognize the user turns of one rollout, read in order.

    A rollout may record one turn in both the current and the older event
    form; the second copy is not a new turn.
    """

    def __init__(self) -> None:
        self._last: tuple[str, str] | None = None

    def text(self, record: dict) -> str | None:
        """The turn's raw text, or ``None`` when the record is not a new turn."""
        payload = record.get("payload")
        if record.get("type") != "event_msg" or not isinstance(payload, dict):
            return None
        form = payload.get("type")
        if form == "user_message":
            text = _codex_text(payload.get("message", ""))
        elif form == "item_completed":
            item = payload.get("item")
            if not isinstance(item, dict) or item.get("type") != "UserMessage":
                return None
            text = _codex_text(item.get("content", ""))
        else:
            return None
        previous, self._last = self._last, (form, text)
        if previous is not None and previous[0] != form and previous[1] == text:
            self._last = None
            return None
        return text


def strip_task_wrapper(text: str) -> str:
    """Unwrap the ``<task>…</task>`` envelope the Codex CLI plugin sends.

    A user turn dispatched from Claude Code's `/codex` plugin arrives wrapped
    in that tag. It is a real user request, not harness noise, so it must not
    be dropped by the leading-``<`` filter — but the tag itself is not worth
    showing in a narrative.
    """
    stripped = text.strip()
    if stripped.startswith("<task>"):
        stripped = stripped[len("<task>"):]
        if stripped.rstrip().endswith("</task>"):
            stripped = stripped.rstrip()[: -len("</task>")]
    return stripped.strip()


# session, token snapshots, branch id, parent id, root thread id,
# records parsed, whether every record was usable
_ParsedRollout = tuple[
    SessionStat | None,
    list[tuple[datetime, dict, str, str | None]],
    str,
    str | None,
    str | None,
    int,
    bool,
]

_USAGE_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
)


def _reconstruct_codex_usage(
    snapshots_by_branch: Mapping[
        str, list[tuple[datetime, dict, str, str | None]],
    ],
    branch_parents: Mapping[str, str | None],
    normalized_windows: Mapping[str, tuple[datetime, datetime]],
    by_model_by_window: Mapping[str, dict[str, ModelUsage]],
    thread_candidates: Mapping[str, list[str] | str] | None = None,
    thread_roots: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Reconstruct token usage across cumulative branches and attribute to windows.

    Each branch_id has a list of
    (timestamp, total_token_usage_dict, model, service_tier).
    Deduplicates snapshots per branch, computes inherited prefix length from
    ancestors, calculates deltas handling counter resets, and accumulates
    positive deltas into the matching windows.
    """
    fields = _USAGE_FIELDS
    ordered_by_branch: dict[
        str, list[tuple[datetime, dict, str, str | None]],
    ] = {}
    for branch_id, snapshots in snapshots_by_branch.items():
        unique: dict[
            tuple, tuple[datetime, dict, str, str | None],
        ] = {}
        for ts, totals, model, service_tier in snapshots:
            key = (
                ts,
                tuple(int(totals.get(field, 0) or 0) for field in fields),
            )
            existing = unique.get(key)
            if existing is None:
                unique[key] = (ts, totals, model, service_tier)
            else:
                chosen_model = (
                    model if existing[2] == "unknown" and model != "unknown"
                    else existing[2]
                )
                if existing[3] == service_tier:
                    chosen_service_tier = service_tier
                elif existing[3] is None:
                    chosen_service_tier = service_tier
                elif service_tier is None:
                    chosen_service_tier = existing[3]
                else:
                    chosen_service_tier = None
                unique[key] = (ts, totals, chosen_model, chosen_service_tier)
        ordered = sorted(
            unique.values(),
            key=lambda item: (
                item[0],
                tuple(int(item[1].get(field, 0) or 0) for field in fields),
            ),
        )
        ordered_by_branch[branch_id] = ordered

    candidates_by_thread: dict[str, list[str]] = {}
    if thread_candidates:
        for k, v in thread_candidates.items():
            if isinstance(v, str):
                candidates_by_thread[k] = [v]
            else:
                candidates_by_thread[k] = list(v)
    elif thread_roots:
        for k, v in thread_roots.items():
            candidates_by_thread[k] = [v]

    thread_by_branch: dict[str, str] = {}
    for thread_id, candidates in candidates_by_thread.items():
        for candidate in candidates:
            thread_by_branch.setdefault(candidate, thread_id)

    def _totals_key(
        snapshot: tuple[datetime, dict, str, str | None],
    ) -> tuple[int, ...]:
        return tuple(
            max(0, int(snapshot[1].get(field, 0) or 0))
            for field in fields
        )

    def _branch_sort_key(b: str) -> tuple[datetime, str]:
        snaps = ordered_by_branch.get(b, [])
        earliest = (
            snaps[0][0]
            if snaps
            else datetime.min.replace(tzinfo=timezone.utc)
        )
        return (earliest, b)

    def _match_prefix(
        child_values: list[tuple[int, ...]],
        child_snapshots: list[tuple[datetime, dict, str, str | None]],
        ancestor_snapshots: list[tuple[datetime, dict, str, str | None]],
    ) -> int:
        if not ancestor_snapshots or not child_values:
            return 0
        ancestor_values = [_totals_key(s) for s in ancestor_snapshots]
        cursor = 0
        matched = 0
        for i, child_val in enumerate(child_values):
            child_ts = child_snapshots[i][0]
            found = None
            for idx in range(cursor, len(ancestor_values)):
                if (
                    ancestor_values[idx] == child_val
                    and ancestor_snapshots[idx][0] <= child_ts
                ):
                    found = idx
                    break
            if found is None:
                break
            matched += 1
            cursor = found + 1
        return matched

    def _copied_thread_prefix_len(
        child_snapshots: list[tuple[datetime, dict, str, str | None]],
        ancestor_snapshots: list[tuple[datetime, dict, str, str | None]],
    ) -> int:
        """Return a provable copied prefix for no-id linear resumes.

        Missing rollout ids force physical paths to remain distinct branches so
        concurrent forks cannot be interleaved.  A top-level resume of the same
        thread can nevertheless copy the ancestor's cumulative history.  Treat
        it as inherited only when every cumulative *change point* from the
        earlier rollout is the leading history of the later rollout, in order
        and no earlier in time.  Divergent siblings therefore stay independent.
        """
        if not child_snapshots or not ancestor_snapshots:
            return 0
        if ancestor_snapshots[-1][0] >= child_snapshots[-1][0]:
            return 0

        ancestor_changes: list[tuple[datetime, tuple[int, ...]]] = []
        for snapshot in ancestor_snapshots:
            value = _totals_key(snapshot)
            if not ancestor_changes or ancestor_changes[-1][1] != value:
                ancestor_changes.append((snapshot[0], value))

        child_changes: list[tuple[int, datetime, tuple[int, ...]]] = []
        for index, snapshot in enumerate(child_snapshots):
            value = _totals_key(snapshot)
            if not child_changes or child_changes[-1][2] != value:
                child_changes.append((index, snapshot[0], value))

        if len(child_changes) < len(ancestor_changes):
            return 0
        for ancestor_change, child_change in zip(
            ancestor_changes,
            child_changes,
        ):
            ancestor_ts, ancestor_value = ancestor_change
            _child_index, child_ts, child_value = child_change
            if ancestor_value != child_value or ancestor_ts > child_ts:
                return 0

        return child_changes[len(ancestor_changes) - 1][0] + 1

    def _eval_lineage_prefix(
        start_ancestor_id: str,
        child_values: list[tuple[int, ...]],
        child_snapshots: list[tuple[datetime, dict, str, str | None]],
    ) -> int:
        lineage_best = 0
        curr_id: str | None = start_ancestor_id
        visited: set[str] = set()
        while curr_id and curr_id not in visited:
            visited.add(curr_id)
            snaps = ordered_by_branch.get(curr_id, [])
            m = _match_prefix(child_values, child_snapshots, snaps)
            lineage_best = max(lineage_best, m)
            curr_id = branch_parents.get(curr_id)
        return lineage_best

    def _inherited_prefix_len(
        branch_id: str,
        snapshots: list[tuple[datetime, dict, str, str | None]],
    ) -> int:
        if not snapshots:
            return 0
        parent_id = branch_parents.get(branch_id)
        child_values = [_totals_key(snapshot) for snapshot in snapshots]

        if parent_id:
            if parent_id in ordered_by_branch:
                candidate_branches = [parent_id]
            elif parent_id in candidates_by_thread:
                candidate_branches = sorted(
                    candidates_by_thread[parent_id],
                    key=_branch_sort_key,
                )
            else:
                candidate_branches = []

            best = 0
            for cand in candidate_branches:
                m = _eval_lineage_prefix(cand, child_values, snapshots)
                best = max(best, m)
            return best

        thread_id = thread_by_branch.get(branch_id)
        if not thread_id:
            return 0

        best = 0
        for candidate in candidates_by_thread.get(thread_id, []):
            if candidate == branch_id:
                continue
            m = _copied_thread_prefix_len(
                snapshots,
                ordered_by_branch.get(candidate, []),
            )
            best = max(best, m)
        return best

    assistant_turns = {key: 0 for key in normalized_windows}
    for branch_id, ordered in ordered_by_branch.items():
        inherited = _inherited_prefix_len(branch_id, ordered)
        previous = {field: 0 for field in fields}
        for index, (ts, totals, model, service_tier) in enumerate(ordered):
            current = {
                field: max(0, int(totals.get(field, 0) or 0))
                for field in fields
            }
            delta = {}
            for field in fields:
                curr_val = current[field]
                prev_val = previous[field]
                if curr_val >= prev_val:
                    delta[field] = curr_val - prev_val
                else:
                    # Cumulative counter reset/decreased mid-branch: treat
                    # the decrease as a new baseline starting from 0
                    # (delta = curr_val) instead of silently dropping tokens
                    # via max(0, ...).
                    delta[field] = curr_val
            previous = current

            if index < inherited:
                continue

            if not any(delta.values()):
                continue

            inp = delta["input_tokens"]
            cached_inp = delta["cached_input_tokens"]
            cw = delta["cache_write_input_tokens"]
            out = delta["output_tokens"]

            uncached_inp = max(0, inp - cached_inp)

            for key, (since, until) in normalized_windows.items():
                if ts < since or ts > until:
                    continue
                mu = by_model_by_window[key].setdefault(
                    model, ModelUsage(model=model),
                )
                mu.turns += 1
                mu.input_tokens += uncached_inp
                mu.cache_read += cached_inp
                mu.cache_creation += cw
                mu.output_tokens += out
                mu.max_request_prompt_tokens = max(
                    mu.max_request_prompt_tokens or 0,
                    uncached_inp + cached_inp + cw,
                )
                mu.record_request_usage(
                    input_tokens=uncached_inp,
                    cache_creation=cw,
                    cache_read=cached_inp,
                    output_tokens=out,
                    prompt_tokens=uncached_inp + cached_inp + cw,
                    service_tier=service_tier,
                )
                assistant_turns[key] += 1

    return assistant_turns


class CodexProvider(BaseAgentProvider):
    """Session provider for OpenAI Codex."""

    def __init__(self, codex_dir: Path | None = None) -> None:
        self._codex_dir = codex_dir
        self._index: dict[str, Path] | None = None
        self._lineage: dict[Path, tuple[str, str | None, str | None]] = {}

    @property
    def codex_dir(self) -> Path:
        # Resolved at call time — see ClaudeCodeProvider.projects_dir.
        if self._codex_dir is not None:
            return self._codex_dir
        return Path.home() / ".codex"

    @property
    def agent_name(self) -> str:
        return "codex"

    def data_roots(self) -> tuple[Path, ...]:
        return (
            self.codex_dir / "sessions",
            self.codex_dir / "archived_sessions",
        )

    def extract_excerpt(self, jsonl_path: Path) -> tuple[str, str]:
        user_msgs: list[str] = []
        assistant_msgs: list[str] = []
        cwd = ""
        user_turns = _UserTurns()

        try:
            with open_rollout(jsonl_path) as handle:
                for raw_line in handle:
                    try:
                        record = json.loads(
                            raw_line.decode("utf-8", errors="ignore")
                        )
                    except json.JSONDecodeError:
                        continue
                    payload = record.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    if not cwd and isinstance(payload.get("cwd"), str):
                        cwd = payload["cwd"]

                    kind = record.get("type")
                    ptype = payload.get("type")
                    role: str | None = None
                    text = ""
                    user_text = user_turns.text(record)
                    if user_text is not None:
                        role = "user"
                        text = strip_task_wrapper(user_text)
                    elif (
                        kind == "response_item"
                        and ptype == "message"
                        and payload.get("role") == "assistant"
                    ):
                        role = "assistant"
                        text = _codex_text(payload.get("content", ""))

                    text = text.strip()
                    if role is None or not include_message(text):
                        continue
                    if role == "user":
                        user_msgs.append(text[:500])
                    else:
                        assistant_msgs.append(text[:500])
        except OSError:
            return jsonl_path.parent.name, ""

        project = jsonl_path.parent.name
        if cwd:
            project = encode_project_dir(worktree_origin(cwd)) or project
        return project, build_excerpt(user_msgs, assistant_msgs)

    def extract_window_evidence(
        self,
        session: SessionStat,
        since: datetime,
        until: datetime,
    ) -> WindowEvidence | None:
        """Return Codex transcript facts authored inside ``[since, until)``.

        The activity and message predicates mirror :meth:`parse_session`:
        event user messages are the sole real-user source, while response
        items supply assistant evidence and tool/message counts. A missing or
        unreadable transcript has no safe bounded substitute, so callers
        receive ``None`` rather than this provider's full-session excerpt from
        ``extract_excerpt`` (which is intentionally unbounded).

        ``session`` must be the **physical** ``SessionStat``: the clipped
        active intervals are derived from its complete timestamp list, which a
        window slice no longer carries.  Passing a slice would silently
        under-report activity, so ``session_slice_for_window`` re-validates the
        returned intervals against the physical session it was given.

        A record whose timestamp does not parse is skipped rather than
        counted: an event that cannot be placed in time cannot be proven to
        belong to this window.
        """

        path = self.transcript_path(session)
        if path is None:
            return None

        window_since, window_until = _usage_windows_utc(
            {"window": (since, until)}
        )["window"]
        timestamps: list[float] = []
        user_msgs: list[str] = []
        assistant_msgs: list[str] = []
        msg_count = 0
        user_msg_count = 0
        first_user_text = ""
        latest_user_text = ""
        user_turns = _UserTurns()

        try:
            with open_rollout(path) as handle:
                for raw_line in handle:
                    try:
                        record = json.loads(
                            raw_line.decode("utf-8", errors="ignore")
                        )
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    payload = record.get("payload")
                    if not isinstance(payload, dict):
                        continue

                    kind = record.get("type")
                    payload_type = payload.get("type")
                    user_text = user_turns.text(record)
                    counts_as_activity = (
                        kind == "response_item"
                        or user_text is not None
                        or (
                            kind == "event_msg"
                            and payload_type == _AGENT_MESSAGE_EVENT
                        )
                    )
                    if not counts_as_activity:
                        continue
                    raw_timestamp = record.get("timestamp")
                    timestamp = _parse_ts(
                        raw_timestamp if isinstance(raw_timestamp, str) else None
                    )
                    if timestamp is None:
                        continue
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=timezone.utc)
                    else:
                        timestamp = timestamp.astimezone(timezone.utc)
                    if not window_since <= timestamp < window_until:
                        continue

                    timestamps.append(timestamp.timestamp())
                    if kind == "response_item":
                        is_message = (
                            payload_type == "message"
                            and payload.get("role") in ("user", "assistant")
                        )
                        is_tool_record = isinstance(payload_type, str) and (
                            payload_type.endswith("_call")
                            or payload_type.endswith("_call_output")
                        )
                        if is_message or is_tool_record:
                            msg_count += 1
                        if (
                            payload_type == "message"
                            and payload.get("role") == "assistant"
                        ):
                            text = _codex_text(payload.get("content", "")).strip()
                            if include_message(text):
                                # build_excerpt owns bounded head+tail compaction.
                                assistant_msgs.append(text)
                        continue

                    if user_text is None:
                        continue
                    msg_count += 1
                    text = strip_task_wrapper(user_text).strip()
                    if text and "tool_use_id" not in text:
                        user_msg_count += 1
                        if not first_user_text:
                            first_user_text = text[:200]
                        latest_user_text = text[:200]
                    if include_message(text):
                        user_msgs.append(text)
        except (OSError, UnicodeError):
            return None

        intervals = clip_active_intervals(
            active_intervals_for_timestamps(session.timestamps),
            window_since,
            window_until,
        )
        final_assistant_text = (
            compact_evidence_text(assistant_msgs[-1], ASSISTANT_EVIDENCE_CHARS)
            if assistant_msgs
            else ""
        )
        return make_window_evidence(
            timestamps=timestamps,
            active_intervals=intervals,
            msg_count=msg_count,
            user_msg_count=user_msg_count,
            first_user_text=first_user_text,
            latest_user_text=latest_user_text,
            final_assistant_text=final_assistant_text,
            excerpt=build_excerpt(user_msgs, assistant_msgs),
        )

    def _transcript_globs(self) -> list[str]:
        return [
            str(root / "**" / f"*{suffix}")
            for root in self.data_roots()
            for suffix in (PLAIN_SUFFIX, COMPRESSED_SUFFIX)
        ]

    def _rollout_paths(self) -> tuple[list[Path], bool]:
        """Every rollout once, and whether every directory could be listed.

        A rollout present in both forms is listed as its plain file only.
        """
        paths: dict[Path, Path] = {}
        complete = True
        for pattern in self._transcript_globs():
            try:
                matches = glob.glob(pattern, recursive=True)
            except OSError:
                complete = False
                continue
            for path_str in matches:
                path = Path(path_str)
                paths.setdefault(path.with_name(rollout_stem(path)), path)
        return list(paths.values()), complete

    def _rollout_lineage(self, path: Path) -> tuple[str, str | None, str | None]:
        """``(branch id, parent id, root thread id)`` from the first metadata row."""
        cached = self._lineage.get(path)
        if cached is not None:
            return cached
        lineage: tuple[str, str | None, str | None] = (str(path), None, None)
        try:
            with open_rollout(path) as handle:
                for raw_line in handle:
                    try:
                        record = json.loads(raw_line)
                    except ValueError:
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("type") == "session_meta"
                        and isinstance(record.get("payload"), dict)
                    ):
                        lineage = _lineage_from_meta(record["payload"], path)
                        break
        except OSError:
            pass
        self._lineage[path] = lineage
        return lineage

    def _load_rollouts(
        self, paths: list[Path], earliest: datetime,
    ) -> list[_ParsedRollout]:
        """Parse the rollouts that can affect a window starting at ``earliest``.

        A compressed rollout last written before ``earliest`` holds no record
        inside any window, so it is parsed only when a parsed rollout continues
        it: cumulative token counts need the ancestor to tell copied history
        from new usage.
        """
        cutoff = earliest.timestamp() - _MTIME_SLACK_SEC
        parsed: list[_ParsedRollout] = []
        older: list[Path] = []
        for path in paths:
            if is_compressed(path):
                try:
                    if path.stat().st_mtime < cutoff:
                        older.append(path)
                        continue
                except OSError:
                    pass
            parsed.append(self._parse_rollout_file(path))

        wanted = {
            ancestor
            for rollout in parsed
            for ancestor in (rollout[3], rollout[4])
            if ancestor
        }
        while older and wanted:
            ancestors: list[Path] = []
            rest: list[Path] = []
            for path in older:
                branch_id, parent_id, thread_id = self._rollout_lineage(path)
                same_thread = parent_id is None and thread_id in wanted
                (ancestors if branch_id in wanted or same_thread else rest).append(path)
            if not ancestors:
                break
            older = rest
            for path in ancestors:
                rollout = self._parse_rollout_file(path)
                parsed.append(rollout)
                wanted.update(a for a in (rollout[3], rollout[4]) if a)
        return parsed

    def _parse_rollout_file(self, jsonl_path: Path) -> _ParsedRollout:
        timestamps: list[datetime] = []
        msg_count = 0
        user_msg_count = 0
        first_user_text = ""
        cwd = ""
        session_id = ""
        delegation_source = ""
        is_automation = False
        is_subagent = False

        current_model = "unknown"
        current_service_tier: str | None = None
        branch_id = str(jsonl_path)
        parent_id: str | None = None
        root_thread_id: str | None = None
        identity_seen = False
        snapshots: list[tuple[datetime, dict, str, str | None]] = []

        records_parsed = 0
        complete = True
        user_turns = _UserTurns()

        try:
            with open_rollout(jsonl_path) as f:
                for raw_line in f:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError:
                        complete = False
                        line = raw_line.decode("utf-8", errors="replace")
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        complete = False
                        continue
                    if not isinstance(d, dict):
                        complete = False
                        continue
                    records_parsed += 1

                    payload = d.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    kind = d.get("type")
                    ptype = payload.get("type")

                    if kind == "session_meta":
                        if not identity_seen:
                            if is_subagent_meta(payload):
                                is_subagent = True
                            if payload.get("originator") == "Claude Code":
                                delegation_source = "claude_code"
                            if payload.get("thread_source") == "automation":
                                is_automation = True
                            branch_id, parent_id, root_thread_id = (
                                _lineage_from_meta(payload, jsonl_path)
                            )
                            identity_seen = True
                        for key in ("id", "session_id"):
                            if not session_id and isinstance(payload.get(key), str):
                                session_id = payload[key]

                    if not cwd and isinstance(payload.get("cwd"), str):
                        cwd = payload["cwd"]

                    if kind == "turn_context":
                        m = payload.get("model")
                        if isinstance(m, str) and m:
                            current_model = m

                    elif kind == "event_msg" and ptype == "thread_settings_applied":
                        settings = payload.get("thread_settings")
                        if isinstance(settings, dict):
                            raw_tier = settings.get("service_tier")
                            if isinstance(raw_tier, str) and raw_tier.strip():
                                current_service_tier = raw_tier.strip().lower()

                    elif kind == "event_msg" and ptype == "token_count":
                        ts_raw = d.get("timestamp")
                        info = (
                            payload.get("info")
                            if isinstance(payload.get("info"), dict)
                            else {}
                        )
                        ttu = (
                            info.get("total_token_usage")
                            if isinstance(info, dict)
                            else None
                        )
                        if ts_raw and isinstance(ttu, dict):
                            ts = _parse_ts(ts_raw)
                            if ts:
                                snapshots.append((
                                    ts, ttu, current_model, current_service_tier,
                                ))
                            else:
                                complete = False
                        else:
                            complete = False

                    user_text = user_turns.text(d)
                    counts_as_activity = (
                        kind == "response_item"
                        or user_text is not None
                        or (kind == "event_msg" and ptype == _AGENT_MESSAGE_EVENT)
                    )
                    if not counts_as_activity:
                        continue

                    ts = _parse_ts(d.get("timestamp"))
                    if ts:
                        timestamps.append(ts)
                    else:
                        complete = False

                    if kind == "response_item":
                        if (
                            ptype == "message"
                            and payload.get("role") in ("user", "assistant")
                        ) or (
                            isinstance(ptype, str)
                            and (
                                ptype.endswith("_call")
                                or ptype.endswith("_call_output")
                            )
                        ):
                            msg_count += 1
                        continue

                    if user_text is not None:
                        raw_text = user_text
                        stripped = raw_text.strip()
                        if stripped.startswith("<codex_delegation>"):
                            delegation_source = "codex_delegation"
                        elif (
                            stripped.startswith("<task>")
                            and not delegation_source
                        ):
                            delegation_source = "claude_code"
                        text = strip_task_wrapper(raw_text)
                        if text and "tool_use_id" not in text:
                            user_msg_count += 1
                            if not first_user_text:
                                first_user_text = text[:200]
                        msg_count += 1
        except OSError:
            complete = False

        stat: SessionStat | None = None
        if not is_subagent and timestamps:
            timestamps.sort()
            active_sec = 0
            for prev, curr in zip(timestamps, timestamps[1:]):
                gap = (curr - prev).total_seconds()
                active_sec += min(gap, GAP_CAP_SEC)

            stat = SessionStat(
                project=encode_project_dir(worktree_origin(cwd)) if cwd else "codex",
                category="",
                session_id=session_id or rollout_stem(jsonl_path),
                start=timestamps[0],
                end=timestamps[-1],
                active_sec=int(active_sec),
                msg_count=msg_count,
                user_msg_count=user_msg_count,
                first_user_text=first_user_text,
                is_scheduled=False,
                cwd=cwd,
                timestamps=[t.timestamp() for t in timestamps],
                agent=self.agent_name,
                path=jsonl_path,
                is_delegated=bool(delegation_source),
                delegation_source=delegation_source,
                is_automation=is_automation,
            )

        return (
            stat,
            snapshots,
            branch_id,
            parent_id,
            root_thread_id,
            records_parsed,
            complete,
        )

    def parse_session(self, jsonl_path: Path) -> SessionStat | None:
        """Parse one Codex rollout transcript into a SessionStat."""
        return self._parse_rollout_file(jsonl_path)[0]

    def collect_usage(
        self,
        since: datetime,
        until: datetime,
        by_model: dict,
    ) -> int:
        return self.collect_usage_for_windows(
            {"window": (since, until)}, {"window": by_model},
        )["window"]

    def collect_usage_for_windows(
        self,
        windows: Mapping[str, tuple[datetime, datetime]],
        by_model_by_window: Mapping[str, dict],
    ) -> dict[str, int]:
        """Aggregate token usage in [since, until] from every relevant rollout."""
        normalized_windows = _usage_windows_utc(windows)
        if not normalized_windows:
            return {}
        snapshots_by_branch: dict[
            str, list[tuple[datetime, dict, str, str | None]],
        ] = {}
        branch_parents: dict[str, str | None] = {}
        thread_branches: dict[str, list[str]] = {}

        paths, _ = self._rollout_paths()
        earliest = min(since for since, _ in normalized_windows.values())
        for _, file_snapshots, branch_id, parent_id, root_thread_id, _, _ in (
            self._load_rollouts(paths, earliest)
        ):
            if file_snapshots:
                snapshots_by_branch.setdefault(branch_id, []).extend(file_snapshots)
                if branch_id not in branch_parents or parent_id is not None:
                    branch_parents[branch_id] = parent_id
                if root_thread_id and parent_id is None:
                    branches = thread_branches.setdefault(root_thread_id, [])
                    if branch_id not in branches:
                        branches.append(branch_id)

        target_by_model: dict[str, dict[str, ModelUsage]] = {
            key: {} for key in normalized_windows
        }
        turns = _reconstruct_codex_usage(
            snapshots_by_branch=snapshots_by_branch,
            branch_parents=branch_parents,
            normalized_windows=normalized_windows,
            by_model_by_window=target_by_model,
            thread_candidates=thread_branches,
        )
        for key, model_dict in target_by_model.items():
            if key not in by_model_by_window:
                continue
            dest = by_model_by_window[key]
            for model, usage in model_dict.items():
                if model in dest:
                    target_mu = dest[model]
                    if not target_mu.request_token_usage:
                        target_mu.merge_request_usage(target_mu)
                    target_mu.turns += usage.turns
                    target_mu.input_tokens += usage.input_tokens
                    target_mu.cache_read += usage.cache_read
                    target_mu.cache_creation += usage.cache_creation
                    target_mu.output_tokens += usage.output_tokens
                    target_mu.max_request_prompt_tokens = max(
                        getattr(target_mu, "max_request_prompt_tokens", None) or 0,
                        getattr(usage, "max_request_prompt_tokens", None) or 0,
                    )
                    target_mu.merge_request_usage(usage)
                else:
                    dest[model] = usage
        return turns

    def collect_snapshot(
        self,
        windows: Mapping[str, tuple[datetime, datetime]],
        *,
        engaged_only: bool = True,
    ) -> ProviderRecord:
        """Derive session and exact-usage facts from one Codex source pass.

        Metrics count unique matched paths, full-parse attempts, successfully
        decoded dictionary records, and zero companion reads. A compressed
        rollout that ``_load_rollouts`` proves irrelevant is enumerated but not
        parsed. Inventory is complete only when enumeration and every parse
        succeed, every non-empty row decodes to a dictionary, and session/usage
        candidate records contain the schema needed for their facts.
        """
        if not windows:
            return ProviderRecord(
                agent=self.agent_name,
                sessions_by_window={},
                by_model_by_window={},
                assistant_turns_by_window={},
                metrics=SnapshotMetrics(
                    sources_enumerated=0,
                    source_opens=0,
                    records_parsed=0,
                    companion_reads=0,
                    record_inventory_complete=False,
                ),
            )

        normalized_windows = _usage_windows_utc(windows)
        source_paths, inventory_complete = self._rollout_paths()
        earliest = min(since for since, _ in normalized_windows.values())

        sessions: list[SessionStat] = []
        source_opens = 0
        records_parsed = 0
        snapshots_by_branch: dict[
            str, list[tuple[datetime, dict, str, str | None]],
        ] = {}
        branch_parents: dict[str, str | None] = {}
        thread_branches: dict[str, list[str]] = {}

        for (
            sess,
            file_snapshots,
            branch_id,
            parent_id,
            root_thread_id,
            file_records,
            file_complete,
        ) in self._load_rollouts(source_paths, earliest):
            source_opens += 1
            records_parsed += file_records
            if not file_complete:
                inventory_complete = False
            if sess is not None:
                if not engaged_only or sess.engaged:
                    sessions.append(sess)
            if file_snapshots:
                snapshots_by_branch.setdefault(branch_id, []).extend(file_snapshots)
                if branch_id not in branch_parents or parent_id is not None:
                    branch_parents[branch_id] = parent_id
                if root_thread_id and parent_id is None:
                    branches = thread_branches.setdefault(root_thread_id, [])
                    if branch_id not in branches:
                        branches.append(branch_id)

        by_model_by_window: dict[str, dict[str, ModelUsage]] = {
            key: {} for key in normalized_windows
        }
        assistant_turns_by_window = _reconstruct_codex_usage(
            snapshots_by_branch=snapshots_by_branch,
            branch_parents=branch_parents,
            normalized_windows=normalized_windows,
            by_model_by_window=by_model_by_window,
            thread_candidates=thread_branches,
        )

        sessions_by_window = {
            key: [
                session
                for session in sessions
                if _datetime_utc(session.end) >= since
                and _datetime_utc(session.start) < until
            ]
            for key, (since, until) in normalized_windows.items()
        }

        return ProviderRecord(
            agent=self.agent_name,
            sessions_by_window=sessions_by_window,
            by_model_by_window=by_model_by_window,
            assistant_turns_by_window=assistant_turns_by_window,
            metrics=SnapshotMetrics(
                sources_enumerated=len(source_paths),
                source_opens=source_opens,
                records_parsed=records_parsed,
                companion_reads=0,
                record_inventory_complete=inventory_complete,
            ),
        )

    def collect_sessions(
        self,
        since: datetime,
        until: datetime | None = None,
        engaged_only: bool = True,
    ) -> list[SessionStat]:
        """All Codex sessions overlapping [since, until)."""
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        if until is not None and until.tzinfo is None:
            until = until.replace(tzinfo=timezone.utc)

        stats: list[SessionStat] = []
        since_ts = since.timestamp()

        paths, _ = self._rollout_paths()
        for path in paths:
            try:
                if path.stat().st_mtime < since_ts:
                    continue
            except OSError:
                continue

            s = self.parse_session(path)
            if not s:
                continue
            if s.end < since:
                continue
            if until is not None and s.start >= until:
                continue
            if engaged_only and not s.engaged:
                continue
            stats.append(s)
        return stats

    def transcript_path(self, sess: SessionStat) -> Path | None:
        """Session id → rollout file, via a tree index built at most once.

        Codex file names are ``rollout-<iso-ts>-<session-id>.jsonl[.zst]``, so the id
        alone does not give the path. Scanning the tree per session cost ~270ms
        × N — 35s on a 130-session week; one index amortizes that to a single
        walk for the whole run.
        """
        found = super().transcript_path(sess)
        if found is not None:
            return found
        if self._index is None:
            index: dict[str, Path] = {}
            for path in self._rollout_paths()[0]:
                stem = rollout_stem(path)
                index.setdefault(stem, path)
                # `rollout-2026-07-22T22-12-59-<uuid>` → also key by the
                # uuid, which is what `session_meta.session_id` reports.
                m = _ROLLOUT_ID_RE.search(stem)
                if m:
                    index.setdefault(m.group(1), path)
            self._index = index
        return self._index.get(sess.session_id)
