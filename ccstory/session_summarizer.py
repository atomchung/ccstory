"""Session-level summaries cached to SQLite, generated through local CLIs.

This is the differentiator: ccusage gives numbers, ccstory gives a one-line
narrative per session.  Narrative work uses the first available configured
local coding-agent CLI; no API key or ccstory-operated service is involved.

Extracted from ting/personal_os/core/session_summarizer.py. Simplified for v1:
  - DB lives at ~/.ccstory/cache.db (not polluting Claude Code's own dir)
  - Externally ``provided`` rows (see ``upsert()``) remain authoritative
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .providers.excerpts import compact_evidence_text, parse_excerpt_blocks

LOG = logging.getLogger("ccstory.summarizer")
DB_PATH = Path.home() / ".ccstory" / "cache.db"
PROJECTS_DIR = Path.home() / ".claude" / "projects"
CLAUDE_MD_PATH = Path.home() / ".claude" / "CLAUDE.md"
CLAUDE_SETTINGS_PATH = Path.home() / ".claude" / "settings.json"
CCSTORY_CONFIG_PATH = Path.home() / ".ccstory" / "config.toml"
CCSTORY_LANG_ENV = "CCSTORY_LANG"
CLAUDE_BIN = "claude"
CODEX_BIN = "codex"
ANTIGRAVITY_BIN = Path.home() / ".local" / "bin" / "agy"
# From agy 1.5.7 a headless run with no saved agentMode starts in Auto, which
# runs shell commands and writes files in the working directory. A session-only
# empty agentMode selects Default, where both are auto-denied. Narration reads
# transcript text and needs neither.
ANTIGRAVITY_READ_ONLY_ARGS = ("--settings", '{"agentMode":""}')

# The CLI accepts free-form language names, but the short codes people
# naturally type (for example ``--lang en``) are ambiguous to a narrative
# model when most of the source material is in another language. Normalize
# only common, unambiguous codes and leave every other value intact.
_LANGUAGE_ALIASES = {
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "zh": "Chinese",
    "zh-tw": "Traditional Chinese",
    "zh-hk": "Traditional Chinese",
    "zh-cn": "Simplified Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
}

# Bump whenever the per-session narrative prompt (_PROMPT_TEMPLATE) is changed
# materially, or when retuning it for a newer/better default `claude` model.
# Cached "generated" summaries carrying a lower prompt_version are treated as
# stale and regenerated on the next `--llm-narrative` run. Keep this an int so
# the comparison `stored < PROMPT_VERSION` is monotonic.
PROMPT_VERSION = 3
CACHE_SCHEMA_VERSION = 7

# Evidence identity is intentionally separate from ``PROMPT_VERSION``.  The
# latter describes how prose is requested; this version describes which
# bounded transcript facts are selected for one summary lane.  Bump the
# relevant lane string when its compaction or metadata contract changes.
SUMMARY_EVIDENCE_POLICY_VERSION = 1
LEGACY_UNKNOWN_EVIDENCE = "legacy_unknown_evidence"
EVIDENCE_UNAVAILABLE = "evidence_unavailable"
_SUMMARY_EVIDENCE_BATCH_LANE = "batch-700-v1"
_SUMMARY_EVIDENCE_SINGLE_LANE = "single-8000-v1"


_CLAUDE_MD_MAX_CHARS = 500


# session_summaries.source vocabulary (#206): every value answers the same
# question — how did this summary text come to be — rather than mixing in
# who wrote it or why. Renamed from the personal-tool vocabulary this module
# was extracted from: record -> provided, auto -> generated,
# fallback -> extracted, skipped -> no_evidence.
#
# Issue #206 proposed "unavailable" for the no-evidence case, but
# summary_evidence_status() already returns "unavailable" with a different
# meaning (an existing generated row whose current evidence could not be
# observed). Reusing the word here would make `summary_source: "unavailable"`
# and `summary_evidence.status: "unavailable"` look like the same fact when
# they are not, so this module uses "no_evidence" instead.
SOURCE_PROVIDED = "provided"        # supplied by an external caller via
                                     # upsert(); never overwritten/regenerated
SOURCE_GENERATED = "generated"      # written by the configured narrator
SOURCE_EXTRACTED = "extracted"      # derived deterministically from the
                                     # transcript, no model involved
SOURCE_NO_EVIDENCE = "no_evidence"  # no usable evidence existed to summarize

# The known, conventional values. Not a closed enum: callers may also write
# their own prefixed values (e.g. "cloud:<branch>"), which are stored and
# returned verbatim and treated as non-authoritative.
KNOWN_SOURCES = frozenset(
    {SOURCE_PROVIDED, SOURCE_GENERATED, SOURCE_EXTRACTED, SOURCE_NO_EVIDENCE}
)

# Legacy (pre-#206) value -> current value. Used by the cache migration that
# rewrites stored rows and by upsert()'s backward-compatible normalization of
# values passed by callers that have not picked up the rename yet.
_LEGACY_SOURCE_ALIASES = {
    "record": SOURCE_PROVIDED,
    "auto": SOURCE_GENERATED,
    "fallback": SOURCE_EXTRACTED,
    "skipped": SOURCE_NO_EVIDENCE,
}


def _build_language_line(language: str) -> str:
    """Render the single-line `Respond in <X>.` directive used for explicit
    language picks (CLI flag, env, ccstory config, settings.json, locale)."""
    normalized = language.strip().replace("_", "-").casefold()
    language = _LANGUAGE_ALIASES.get(normalized, language.strip())
    return (
        f"Respond in {language}. "
        f"The input summaries may be in a different language — still respond ONLY in {language}, translating concepts as needed. "
        "Keep the same length / format limits regardless of language."
    )


@lru_cache(maxsize=1)
def language_directive(path: Path | None = None) -> str:
    """Build the prompt block that tells `claude -p` what language to use.

    Resolution chain (high → low priority):
      1. ``$CCSTORY_LANG`` env var — shell-scoped or set by ``--lang``.
      2. ``~/.ccstory/config.toml`` ``language`` field — ccstory's own
         persistent override (top-level, written by hand or by
         ``ccstory category set`` rewrites that preserve it).
      3. ``~/.claude/CLAUDE.md`` — pasted verbatim so any custom
         directives the user wrote there stick (not just language).
      4. ``~/.claude/settings.json`` ``"language"`` field — set by
         Claude Code's ``/config`` UI (issue #55).
      5. System locale (``$LANG`` / ``locale.getlocale()``) — only
         when it resolves to a non-English language; English locales
         fall through to step 6.
      6. Hardcoded ``Respond in English.``

    Steps 1, 2, 4, 5 render the short single-line directive. Step 3
    pastes the markdown verbatim because CLAUDE.md can carry richer
    directives than just a language hint.

    Cached because every prompt assembly calls it; flushed only on
    process restart, which matches the edit cadence of the inputs.
    """
    env_lang = os.environ.get(CCSTORY_LANG_ENV, "").strip()
    if env_lang:
        return _build_language_line(env_lang)

    ccstory_lang = _read_ccstory_language()
    if ccstory_lang:
        return _build_language_line(ccstory_lang)

    target = path or CLAUDE_MD_PATH
    try:
        text = target.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        text = ""
    if text:
        excerpt = text[:_CLAUDE_MD_MAX_CHARS]
        return (
            "The user's ~/.claude/CLAUDE.md begins below between the markers. "
            "If it specifies a response language, respect it; otherwise default "
            "to English. Keep the same length / format limits regardless of "
            "language.\n"
            "--- CLAUDE.md ---\n"
            f"{excerpt}\n"
            "--- end ---"
        )
    settings_lang = _read_settings_language()
    if settings_lang:
        return _build_language_line(settings_lang)
    locale_lang = _detect_system_locale()
    if locale_lang:
        return _build_language_line(locale_lang)
    return "Respond in English."


def _read_settings_language(path: Path | None = None) -> str | None:
    """Return the top-level ``language`` field from ``~/.claude/settings.json``.

    Returns ``None`` when the file is missing, malformed JSON, or the
    field is absent / empty / non-string. Errors are swallowed silently
    because this is a soft fallback — a broken settings file should
    degrade to English, not crash ccstory.
    """
    target = path or CLAUDE_SETTINGS_PATH
    try:
        text = target.read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    lang = data.get("language") if isinstance(data, dict) else None
    if isinstance(lang, str) and lang.strip():
        return lang.strip()
    return None


def _read_ccstory_language(path: Path | None = None) -> str | None:
    """Return the top-level ``language`` field from ``~/.ccstory/config.toml``.

    Mirrors ``_read_settings_language`` but reads ccstory's own config so
    users who don't touch Claude Code's settings.json (or override its
    value just for ccstory output) have a place to set it. Errors degrade
    silently to ``None`` so a malformed config falls through to lower
    layers rather than crashing.
    """
    target = path or CCSTORY_CONFIG_PATH
    if not target.exists():
        return None
    try:
        import tomllib  # py 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            return None
    try:
        with target.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError):
        return None
    lang = data.get("language") if isinstance(data, dict) else None
    if isinstance(lang, str) and lang.strip():
        return lang.strip()
    return None


@lru_cache(maxsize=1)
def _read_ccstory_config(path: Path | None = None) -> dict:
    """Return ccstory's TOML config, or an empty mapping on malformed input.

    Cached like ``language_directive`` above: every ``narrative_backends()``
    call (in turn called once per candidate session by
    ``narrative_config_fingerprint()``) otherwise re-opens and re-parses this
    file. Flushed only on process restart — config edits take effect on the
    next run, matching ``language_directive``'s contract. Callers must treat
    the returned dict as read-only; it is shared across every call site.
    """
    target = path or CCSTORY_CONFIG_PATH
    if not target.exists():
        return {}
    try:
        import tomllib  # py 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            return {}
    try:
        with target.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def narrative_backends(path: Path | None = None) -> tuple[NarrativeBackend, ...]:
    """Resolve explicit local narrator backends from ``[narrative]`` config.

    Defaults are deliberately economical and ordered by the requested coding
    agent preference: Claude Sonnet, Codex GPT-5.6 Terra, then Antigravity
    Gemini 4 Hydrogen low.  Invalid entries are ignored rather than silently
    creating a model-less call; an empty ``providers`` list explicitly opts
    out of all LLM work.
    """
    block = _read_ccstory_config(path).get("narrative")
    if not isinstance(block, dict):
        return _DEFAULT_NARRATIVE_BACKENDS
    providers = block.get("providers")
    if providers is None:
        selected = [backend.provider for backend in _DEFAULT_NARRATIVE_BACKENDS]
    elif isinstance(providers, list) and all(isinstance(v, str) for v in providers):
        selected = [v.strip().lower() for v in providers]
    else:
        LOG.warning("ignoring malformed [narrative].providers; using defaults")
        return _DEFAULT_NARRATIVE_BACKENDS

    defaults = {backend.provider: backend for backend in _DEFAULT_NARRATIVE_BACKENDS}
    resolved: list[NarrativeBackend] = []
    seen: set[str] = set()
    for provider in selected:
        if provider in seen:
            continue
        seen.add(provider)
        default = defaults.get(provider)
        if default is None:
            LOG.warning("ignoring unsupported narrative provider %r", provider)
            continue
        override = block.get(provider)
        override = override if isinstance(override, dict) else {}
        model = override.get("model", default.model)
        if not isinstance(model, str) or not model.strip():
            LOG.warning("ignoring narrative provider %r without a model", provider)
            continue
        effort = override.get("effort", default.effort)
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            LOG.warning("ignoring invalid effort for narrative provider %r", provider)
            continue
        resolved.append(NarrativeBackend(provider, model.strip(), effort.strip() if effort else None))
    return tuple(resolved)


def narrative_config_fingerprint() -> str:
    """Stable cache identity for the configured backend order and models."""
    return _cache_fingerprint(
        "narrative-backends",
        *(
            f"{backend.provider}:{backend.model}:{backend.effort or ''}"
            for backend in narrative_backends()
        ),
    )


_LOCALE_NAMES: dict[str, str] = {
    "zh_TW": "Traditional Chinese",
    "zh_HK": "Traditional Chinese",
    "zh_CN": "Simplified Chinese",
    "zh_SG": "Simplified Chinese",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt_BR": "Brazilian Portuguese",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
}


def _detect_system_locale() -> str | None:
    """Return a human-readable language name inferred from the OS locale.

    Resolution order: ``locale.getlocale()`` then ``$LC_ALL`` / ``$LANG``.
    Returns ``None`` for unset / ``C`` / ``POSIX`` / English locales —
    the caller falls back to the hardcoded English directive in those
    cases, matching pre-locale-fallback behavior so existing English
    users see no change.
    """
    lang_tag = ""
    try:
        import locale as _locale
        lang_tag = _locale.getlocale()[0] or ""
    except (ValueError, ImportError):
        lang_tag = ""
    if not lang_tag:
        lang_tag = os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    if not lang_tag:
        return None
    base = lang_tag.split(".", 1)[0].split("@", 1)[0]
    if base in ("", "C", "POSIX"):
        return None
    primary = base.split("_", 1)[0].lower()
    if primary == "en":
        return None
    return _LOCALE_NAMES.get(base) or _LOCALE_NAMES.get(primary) or base


@dataclass
class SessionSummary:
    session_id: str
    summary: str
    source: str  # SOURCE_PROVIDED | SOURCE_GENERATED | SOURCE_EXTRACTED |
                 # SOURCE_NO_EVIDENCE | a caller-defined value (e.g. "cloud:<branch>")
    project: str | None = None
    created_at: float = 0.0
    # Version of the per-session prompt (_PROMPT_TEMPLATE / PROMPT_VERSION)
    # that produced a "generated" summary. Used to detect staleness so a
    # later release can refresh summaries when the prompt — or the model
    # it's tuned for — improves. 0 / None for extracted/no_evidence/legacy rows.
    prompt_version: int = 0
    # The backend that actually wrote a ``generated`` summary.  ``None`` is
    # kept for extracted, no-evidence, externally provided, and
    # pre-provenance cache rows; callers must never infer a model for those
    # records.
    narrator_provider: str | None = None
    narrator_model: str | None = None
    narrator_fingerprint: str = ""
    # The evidence basis that produced ``summary`` and the latest evidence
    # observed for that session.  These values stay private cache metadata;
    # public surfaces expose only ``summary_evidence_status()``.
    evidence_fingerprint: str = field(default="", repr=False)
    observed_evidence_fingerprint: str = field(default="", repr=False)


def summary_evidence_status(summary: SessionSummary | None) -> str:
    """Return public-safe evidence provenance for one detailed summary.

    The helper is pure: it never opens a transcript or cache and never exposes
    a fingerprint.  ``SOURCE_PROVIDED`` and extractive ``SOURCE_EXTRACTED``
    rows are not narrator-evidence products, while a missing cache row
    (including a native provider title) is likewise ``not_applicable``.
    """
    if summary is None or summary.source in (SOURCE_PROVIDED, SOURCE_EXTRACTED):
        return "not_applicable"
    if summary.source == SOURCE_NO_EVIDENCE:
        return "unavailable"
    if summary.source != SOURCE_GENERATED:
        return "not_applicable"
    basis = summary.evidence_fingerprint
    observed = summary.observed_evidence_fingerprint
    if basis == LEGACY_UNKNOWN_EVIDENCE or not basis:
        return "legacy"
    if observed == EVIDENCE_UNAVAILABLE or not observed:
        return "unavailable"
    return "current" if basis == observed else "stale"


def summary_is_synthesis_eligible(summary: SessionSummary | None) -> bool:
    """Whether detailed prose may be amplified into a fresh derived claim."""
    if summary is None:
        return False
    if summary.source == SOURCE_PROVIDED:
        return True
    return (
        summary.source == SOURCE_GENERATED
        and summary_evidence_status(summary) == "current"
    )


@dataclass(frozen=True)
class NarrativeBackend:
    """One configured local CLI backend, in fallback priority order."""

    provider: str
    model: str
    effort: str | None = None


@dataclass(frozen=True)
class NarrativeCall:
    """Successful LLM response plus the exact configured provenance."""

    stdout: str
    provider: str
    model: str


@dataclass
class NarrativeBudget:
    """One wall-clock allowance shared by every narrator lane in a recap.

    This is deliberately invocation-local: it controls responsiveness without
    persisting transcript-derived timing data.  A cache hit consumes no budget.
    """

    total_sec: float = 90.0
    batch_deadline_sec: float = 45.0
    started_at: float | None = None
    completed_calls: int = 0
    timed_out_calls: int = 0
    stopped_reason: str | None = None
    batch_durations: list[float] = field(default_factory=list)
    # Execution metadata only.  Never put prompts, generated prose, session
    # ids, project paths, or stderr in this lane: it is emitted in report JSON
    # and is intended to explain responsiveness rather than retain content.
    trace: list[dict[str, object]] = field(default_factory=list)
    _active_lane: str = field(default="unspecified", init=False, repr=False)
    _call_lane: str = field(default="unspecified", init=False, repr=False)
    _call_deadline_sec: float = field(default=0.0, init=False, repr=False)

    @staticmethod
    def _lane_name(lane: str | None) -> str:
        """Return a compact, non-content label suitable for public metadata."""
        if not isinstance(lane, str):
            return "unspecified"
        cleaned = "_".join(lane.strip().lower().split())
        return cleaned[:64] or "unspecified"

    @contextmanager
    def lane(self, lane: str):
        """Attribute a caller's next narrator work to a stable lane name.

        The context form preserves the long-standing ``run_llm_p(prompt,
        timeout, budget=...)`` seam used by library callers and test doubles.
        New callers may instead pass ``lane=`` directly to ``begin_call`` or
        ``run_llm_p``.
        """
        previous = self._active_lane
        self._active_lane = self._lane_name(lane)
        try:
            yield self
        finally:
            self._active_lane = previous

    def _record(self, event: str, **metadata: object) -> None:
        self.trace.append({"event": event, **metadata})

    def remaining_sec(self) -> float:
        if self.started_at is None:
            return self.total_sec
        return max(0.0, self.total_sec - (time.monotonic() - self.started_at))

    def begin_call(
        self, requested_timeout: float, *, lane: str | None = None,
    ) -> tuple[float, float] | None:
        """Reserve one call under the shared budget and its per-call deadline.

        The two-value return remains compatible with older callers.  ``lane``
        is optional metadata, not an additional scheduling policy, so adding
        it cannot change their timeout behavior.
        """
        if self.started_at is None:
            self.started_at = time.monotonic()
        remaining = self.remaining_sec()
        call_lane = self._lane_name(lane) if lane is not None else self._active_lane
        if remaining <= 0:
            self.stopped_reason = "budget_exhausted"
            self._record(
                "call", lane=call_lane, outcome="budget_exhausted",
                elapsed_sec=0.0, requested_timeout_sec=round(float(requested_timeout), 3),
            )
            return None
        allowed = min(float(requested_timeout), self.batch_deadline_sec, remaining)
        self._call_lane = call_lane
        self._call_deadline_sec = max(0.01, allowed)
        return time.monotonic(), self._call_deadline_sec

    def record_provider_attempt(
        self,
        provider: str,
        model: str,
        *,
        outcome: str,
        fallback: bool,
        elapsed_sec: float,
    ) -> None:
        """Record one provider attempt without retaining request/response data."""
        self._record(
            "provider_attempt", lane=self._call_lane, provider=provider,
            model=model, outcome=outcome, fallback=fallback,
            elapsed_sec=round(max(0.0, elapsed_sec), 3),
        )

    def record_batch(
        self, lane: str, completed: int, total: int, item_count: int, *,
        outcome: str = "completed",
        requested_count: int | None = None,
        valid_count: int | None = None,
        recovered_count: int | None = None,
        untried_count: int | None = None,
        unresolved_count: int | None = None,
        elapsed_sec: float | None = None,
    ) -> None:
        """Capture coarse batch progress, never individual work-item identity."""
        metadata: dict[str, object] = {
            "event": "batch",
            "lane": self._lane_name(lane),
            "completed": completed,
            "total": total,
            "item_count": item_count,
            "outcome": outcome,
        }
        for name, value in (
            ("requested_count", requested_count),
            ("valid_count", valid_count),
            ("recovered_count", recovered_count),
            ("untried_count", untried_count),
            ("unresolved_count", unresolved_count),
        ):
            if value is not None:
                metadata[name] = max(0, int(value))
        if elapsed_sec is not None:
            metadata["elapsed_sec"] = round(max(0.0, elapsed_sec), 3)
        self.trace.append(metadata)

    def finish_call(
        self, started: float, *, timed_out: bool = False, success: bool = False,
    ) -> None:
        elapsed = time.monotonic() - started
        self.batch_durations.append(elapsed)
        self.completed_calls += 1
        if timed_out:
            self.timed_out_calls += 1
        self._record(
            "call", lane=self._call_lane,
            outcome="success" if success else ("timed_out" if timed_out else "failed"),
            elapsed_sec=round(max(0.0, elapsed), 3),
            deadline_sec=round(self._call_deadline_sec, 3),
        )
        if self.remaining_sec() <= 0:
            self.stopped_reason = "budget_exhausted"

    def status(self) -> dict[str, object]:
        spent = 0.0 if self.started_at is None else self.total_sec - self.remaining_sec()
        lanes: dict[str, dict[str, object]] = {}
        for event in self.trace:
            lane = event.get("lane")
            if not isinstance(lane, str):
                continue
            summary = lanes.setdefault(
                lane,
                {"calls": 0, "successful_calls": 0, "failed_calls": 0,
                 "timed_out_calls": 0, "fallback_successes": 0, "batches": 0},
            )
            if event["event"] == "call":
                outcome = event.get("outcome")
                if outcome != "budget_exhausted":
                    summary["calls"] = int(summary["calls"]) + 1
                if outcome == "success":
                    summary["successful_calls"] = int(summary["successful_calls"]) + 1
                elif outcome == "timed_out":
                    summary["timed_out_calls"] = int(summary["timed_out_calls"]) + 1
                elif outcome not in ("budget_exhausted",):
                    summary["failed_calls"] = int(summary["failed_calls"]) + 1
            elif event["event"] == "provider_attempt":
                if event.get("outcome") == "success" and event.get("fallback"):
                    summary["fallback_successes"] = int(summary["fallback_successes"]) + 1
            elif event["event"] == "batch":
                summary["batches"] = int(summary["batches"]) + 1
        return {
            "total_sec": round(self.total_sec, 1),
            "spent_sec": round(max(0.0, spent), 1),
            "remaining_sec": round(self.remaining_sec(), 1),
            "completed_calls": self.completed_calls,
            "timed_out_calls": self.timed_out_calls,
            "stopped_reason": self.stopped_reason,
            "partial": bool(self.stopped_reason or self.timed_out_calls),
            "lanes": lanes,
            "trace": list(self.trace),
        }


_DEFAULT_NARRATIVE_BACKENDS: tuple[NarrativeBackend, ...] = (
    NarrativeBackend("claude", "sonnet"),
    NarrativeBackend("codex", "gpt-5.6-terra"),
    NarrativeBackend("antigravity", "gemini-4-hydrogen-low", "low"),
)
_NARRATIVE_PROVIDER_NAMES = frozenset(b.provider for b in _DEFAULT_NARRATIVE_BACKENDS)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the columns SQLite currently exposes for ``table``."""
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _migration_1_baseline(conn: sqlite3.Connection) -> None:
    """Create/adopt the pre-fingerprint schema (#101).

    Databases shipped before ``PRAGMA user_version`` may already contain any
    subset of these tables.  ``CREATE IF NOT EXISTS`` plus the guarded column
    add makes adopting them deterministic without dropping cached rows.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_summaries (
            session_id     TEXT PRIMARY KEY,
            summary        TEXT NOT NULL,
            source         TEXT NOT NULL,
            project        TEXT,
            created_at     REAL NOT NULL,
            prompt_version INTEGER
        )
        """
    )
    if "prompt_version" not in _table_columns(conn, "session_summaries"):
        conn.execute(
            "ALTER TABLE session_summaries ADD COLUMN prompt_version INTEGER"
        )
    # Preserve the old adoption contract: existing summaries are stamped as
    # current rather than unexpectedly re-burning per-session Claude calls.
    conn.execute(
        "UPDATE session_summaries SET prompt_version = ? "
        "WHERE prompt_version IS NULL",
        (PROMPT_VERSION,),
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS period_aggregates (
            period_key   TEXT NOT NULL,
            category     TEXT NOT NULL,
            summary      TEXT NOT NULL,
            session_ids  TEXT NOT NULL,
            created_at   REAL NOT NULL,
            PRIMARY KEY (period_key, category)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS comparison_narratives (
            current_key  TEXT NOT NULL,
            previous_key TEXT NOT NULL,
            signature    TEXT NOT NULL,
            narrative    TEXT NOT NULL,
            created_at   REAL NOT NULL,
            PRIMARY KEY (current_key, previous_key)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_content_buckets (
            session_id TEXT PRIMARY KEY,
            bucket     TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    declaration: str,
) -> None:
    """Idempotently add one migration-owned column."""
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


def _migration_2_cache_fingerprints(conn: sqlite3.Connection) -> None:
    """Add per-family input fingerprints used by #102/#65."""
    # Reassert the baseline so a manually edited/incomplete user_version=1 DB
    # still gets a coherent schema rather than a cryptic ALTER failure.
    _migration_1_baseline(conn)
    for table in (
        "period_aggregates",
        "comparison_narratives",
        "session_content_buckets",
    ):
        _add_column_if_missing(
            conn, table, "input_fingerprint", "TEXT NOT NULL DEFAULT ''",
        )


def _migration_3_adopt_legacy_classifications(conn: sqlite3.Connection) -> None:
    """Stamp pre-fingerprint classification rows with the current fingerprint.

    Migration 2 backfilled ``input_fingerprint = ''`` — a value no read path
    ever matches — so every pre-existing classification silently stopped
    resolving (#118). The cache-only readers (trends / compare) never fire
    fresh LLM calls, so for them the orphaned rows could never lazily heal
    either: old windows degraded to fallback buckets permanently. Adopting
    the rows under the *current* config mirrors what migration 1 does for
    ``prompt_version``: zero re-burn for cache that is still meaningful.

    ``period_aggregates`` / ``comparison_narratives`` are deliberately left
    unstamped: their prompts changed after v0.5.1, and re-synthesis costs a
    few calls per window rather than one per session.
    """
    # Same manually-edited-DB guard migration 2 applies to a v1 DB: reassert
    # the full v2 shape so the UPDATE below cannot hit a missing column.
    _migration_2_cache_fingerprints(conn)
    conn.execute(
        "UPDATE session_content_buckets SET input_fingerprint = ? "
        "WHERE input_fingerprint = ''",
        (_content_classification_fingerprint(),),
    )


def _migration_4_narrator_provenance(conn: sqlite3.Connection) -> None:
    """Track the configured narrator behind every generated prose cache row.

    Existing auto summaries intentionally keep empty provenance.  They become
    stale on the next ``--llm-narrative`` run, which prevents a legacy Claude
    cache entry from being presented as if it had used the new explicit model
    policy.
    """
    _migration_3_adopt_legacy_classifications(conn)
    for table in (
        "session_summaries",
        "period_aggregates",
        "comparison_narratives",
    ):
        _add_column_if_missing(conn, table, "narrator_provider", "TEXT")
        _add_column_if_missing(conn, table, "narrator_model", "TEXT")
    _add_column_if_missing(
        conn, "session_summaries", "narrator_fingerprint",
        "TEXT NOT NULL DEFAULT ''",
    )


def _migration_5_summary_evidence_identity(conn: sqlite3.Connection) -> None:
    """Add lazy evidence identity without scanning any transcript.

    Existing generated rows are useful history, but their exact narrator input
    cannot be reconstructed from SQLite alone.  Mark them explicitly as
    legacy-unknown; a later selected LLM run observes current evidence and
    refreshes only that selected row.  Non-generated rows are not evidence-
    bound and retain empty metadata.
    """
    _migration_4_narrator_provenance(conn)
    _add_column_if_missing(
        conn, "session_summaries", "evidence_fingerprint",
        "TEXT NOT NULL DEFAULT ''",
    )
    _add_column_if_missing(
        conn, "session_summaries", "observed_evidence_fingerprint",
        "TEXT NOT NULL DEFAULT ''",
    )
    # NOTE: 'auto' is a fixed historical literal, not SOURCE_GENERATED. This
    # migration runs before migration 6 renames the vocabulary, so rows here
    # still carry the pre-#206 value no matter what the constant is named
    # today.
    conn.execute(
        """UPDATE session_summaries
           SET evidence_fingerprint = ?,
               observed_evidence_fingerprint = ?
           WHERE source = 'auto' AND evidence_fingerprint = ''""",
        (LEGACY_UNKNOWN_EVIDENCE, LEGACY_UNKNOWN_EVIDENCE),
    )


def _migration_6_source_vocabulary(conn: sqlite3.Connection) -> None:
    """Rewrite ``session_summaries.source`` onto the #206 one-axis vocabulary.

    Rewrites only the four known legacy values (``_LEGACY_SOURCE_ALIASES``):
    ``record``/``auto``/``fallback``/``skipped`` become ``provided``/
    ``generated``/``extracted``/``no_evidence``. Every other stored value —
    including caller-defined ``prefix:...`` values such as ``cloud:<branch>``
    written by external integrations — never matched this vocabulary and is
    left byte-for-byte untouched.
    """
    _migration_5_summary_evidence_identity(conn)
    for legacy, current in _LEGACY_SOURCE_ALIASES.items():
        conn.execute(
            "UPDATE session_summaries SET source = ? WHERE source = ?",
            (current, legacy),
        )


def _migration_7_session_corrections(conn: sqlite3.Connection) -> None:
    """Add ``session_corrections`` — durable user overrides for one physical
    session's summary/category (#191 PR A: storage + pure resolution API).

    Keyed by ``(session_id, field)`` where ``session_id`` is the *public*
    physical-session id (see ``session_identity.public_session_id`` — the
    same id ``provided`` rows and public output already use), never a
    window-slice evidence id. ``field`` is a closed MVP enum (``summary`` /
    ``category``) enforced in Python by ``ccstory.corrections``, not by a
    SQLite CHECK constraint, so this migration only shapes storage.

    ``status`` defaults to the literal ``'current'`` (duplicated from
    ``corrections.STATUS_CURRENT`` rather than imported, to avoid a circular
    import: ``ccstory.corrections`` depends on this module for
    ``cache_session()``, not the other way around). Comparing a correction's
    ``base_evidence_fingerprint`` against live evidence and flipping this
    column to ``'evidence_changed'`` is explicitly out of scope here — that
    integration is issue #191 PR B, gated on this migration but not part of
    it. ``ccstory.corrections`` never regresses this column silently.
    """
    _migration_6_source_vocabulary(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_corrections (
            session_id                 TEXT NOT NULL,
            field                      TEXT NOT NULL,
            value                      TEXT NOT NULL,
            created_at                 REAL NOT NULL,
            updated_at                 REAL NOT NULL,
            base_evidence_fingerprint  TEXT NOT NULL DEFAULT '',
            status                     TEXT NOT NULL DEFAULT 'current',
            note                       TEXT,
            PRIMARY KEY (session_id, field)
        )
        """
    )


_MIGRATIONS: tuple[Callable[[sqlite3.Connection], None], ...] = (
    _migration_1_baseline,
    _migration_2_cache_fingerprints,
    _migration_3_adopt_legacy_classifications,
    _migration_4_narrator_provenance,
    _migration_5_summary_evidence_identity,
    _migration_6_source_vocabulary,
    _migration_7_session_corrections,
)
assert len(_MIGRATIONS) == CACHE_SCHEMA_VERSION


class _CacheSchemaTooNew(sqlite3.DatabaseError):
    """Raised when an older ccstory binary opens a newer cache schema."""


class CacheUnavailable(RuntimeError):
    """``~/.ccstory/cache.db`` cannot be opened — corrupt, locked, or
    written by a newer ccstory.

    Raised instead of ``SystemExit`` because ccstory also runs in-process
    inside other tools (``build_recap()`` library consumers, the MCP
    server), and ``SystemExit`` subclasses ``BaseException`` — a host's
    ``except Exception`` cannot catch it, so one bad cache file would kill
    the whole host process (#119). The CLI catches this at its entry point
    and preserves the old behavior exactly: message to stderr, exit 1.

    ``str(exc)`` is the complete user-facing message, ``ccstory:``-prefixed
    lines included.
    """


def _run_migrations(conn: sqlite3.Connection) -> None:
    """Apply missing cache migrations in ordered transactions."""
    current = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if current > CACHE_SCHEMA_VERSION:
        raise _CacheSchemaTooNew(
            f"cache schema {current} is newer than supported "
            f"version {CACHE_SCHEMA_VERSION}"
        )
    for target in range(current + 1, CACHE_SCHEMA_VERSION + 1):
        try:
            conn.execute("BEGIN")
            _MIGRATIONS[target - 1](conn)
            conn.execute(f"PRAGMA user_version = {target}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def _corrupt_cache_message(e: Exception) -> str:
    """The recovery hint for a cache SQLite refuses to parse."""
    return (
        f"ccstory: error: cache at {DB_PATH} is corrupted ({e}).\n"
        f"ccstory: to reset, delete the file and re-run:\n"
        f"    rm {DB_PATH}\n"
        f"You'll lose cached per-session narratives + bucket assignments; "
        f"sessions get re-summarized on the next run."
    )


_verified_db_stamps: set[tuple[Path, int, int]] = set()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(DB_PATH))
        stat = DB_PATH.stat()
        stamp = (DB_PATH, stat.st_mtime_ns, stat.st_size)
        if stamp not in _verified_db_stamps:
            # PRAGMA schema_version forces SQLite to parse the file early, so a
            # corrupt cache gets the existing actionable recovery hint.
            conn.execute("PRAGMA schema_version").fetchone()
            _run_migrations(conn)
            stat = DB_PATH.stat()
            _verified_db_stamps.add((DB_PATH, stat.st_mtime_ns, stat.st_size))
        return conn
    except _CacheSchemaTooNew as e:
        if conn is not None:
            conn.close()
        raise CacheUnavailable(
            f"ccstory: error: cache at {DB_PATH} was written by a newer "
            f"ccstory ({e}).\n"
            "ccstory: upgrade ccstory before opening this cache; the file "
            "was left untouched."
        ) from e
    except sqlite3.OperationalError as e:
        if conn is not None:
            conn.close()
        if "locked" in str(e).lower():
            # Transient concurrency (another ccstory process holds the DB,
            # e.g. two runs racing the one-shot migration) — advising `rm`
            # here would destroy a healthy cache over a retryable condition.
            raise CacheUnavailable(
                f"ccstory: error: cache at {DB_PATH} is locked by another "
                f"process ({e}).\n"
                "ccstory: another ccstory run (or a tool embedding it) is "
                "using the cache — retry once it finishes."
            ) from e
        raise CacheUnavailable(_corrupt_cache_message(e)) from e
    except sqlite3.DatabaseError as e:
        if conn is not None:
            conn.close()
        raise CacheUnavailable(_corrupt_cache_message(e)) from e
    except Exception:
        if conn is not None:
            conn.close()
        raise
    assert conn is not None
    return conn


# --- Scoped connection reuse (#175) ------------------------------------------
#
# `_connect()` above is the verified/migrated connection primitive: every
# call opens a fresh `sqlite3.Connection` — cheap once #185's stamp check
# skips re-verification, but still one OS-level file open per call. A caller
# that makes several cache calls in a row (a batch backfill, or the whole
# `build_recap()` pipeline) can instead open ONE scope and let every nested
# call reuse it:
#
#     with cache_session() as cache:
#         upsert(...)
#         get_many(...)
#
# Every module-level cache function below already opens its own
# `cache_session()` internally, so a plain direct call — `upsert(...)` with
# no surrounding `with` — keeps working exactly as before this existed: its
# own scope has nothing to reuse, so it opens and closes a short-lived
# connection, one call in, one call out.
#
# This is deliberately NOT a process-global singleton — ccstory runs inside
# long-lived MCP/library hosts, and a connection cached at module scope would
# go stale the moment `cache.db` changes underneath it (tests routinely
# monkeypatch `DB_PATH` between calls), or unsafely cross a thread/process
# boundary a plain global cannot see. The active session instead lives in a
# context-local, and every reuse attempt re-checks it is still safe: same
# `DB_PATH`, same process, same thread. Any mismatch — including a forked
# child process, which copies the parent's context-local verbatim but must
# never share its open file descriptor — is treated as "no active session,"
# and the caller transparently falls back to its own scope.
@dataclass(frozen=True)
class CacheSession:
    """One verified/migrated connection, scoped to the process/thread/
    `DB_PATH` that opened it.

    Never obtained directly — `cache_session()` is the only supported way
    to create or reuse one; nothing outside this module should construct
    this class or read `.conn` off it.
    """

    conn: sqlite3.Connection
    db_path: Path
    pid: int
    thread_id: int


_active_session: "contextvars.ContextVar[CacheSession | None]" = (
    contextvars.ContextVar("_ccstory_cache_session", default=None)
)


def _reusable_active_session() -> CacheSession | None:
    """The active `CacheSession`, if one exists and is safe to reuse here.

    "Safe" means all three of `DB_PATH`, process, and thread still match
    what was true when the session was opened. `sqlite3.Connection` objects
    are not safe to share across threads or processes, and a session bound
    to a `DB_PATH` that has since changed would silently keep writing to
    the wrong file — either mismatch means treat this as "no active
    session" and let the caller open its own scope instead.
    """
    session = _active_session.get()
    if session is None:
        return None
    if (
        session.db_path != DB_PATH
        or session.pid != os.getpid()
        or session.thread_id != threading.get_ident()
    ):
        return None
    return session


@contextmanager
def cache_session():
    """Scope a block of cache calls to one shared verified/migrated
    connection; see the module comment above for the full rationale.

    Nesting is safe and cheap: an inner `cache_session()` call that matches
    the outer one's `DB_PATH`/process/thread reuses its connection and never
    closes it — only the outermost scope, on exit, actually does. An
    exception inside any scope (inner or outer) rolls back the connection
    first, so a partial statement from a failed nested call never lingers
    for the next call to trip over; the outer scope alone also closes the
    connection afterward.

    A shared connection may legitimately still be open while a slow
    narrator (LLM) subprocess, `git`, or network call runs between two
    nested cache calls in the same flow — that alone never blocks another
    process. What actually matters, and is unaffected by sharing the
    connection, is that no *write transaction* is left open across such a
    call: every write in this module commits immediately after its own
    `execute()`, nested or not.
    """
    outer = _reusable_active_session()
    if outer is not None:
        try:
            yield outer.conn
        except BaseException:
            outer.conn.rollback()
            raise
        return

    conn = _connect()
    session = CacheSession(
        conn=conn,
        db_path=DB_PATH,
        pid=os.getpid(),
        thread_id=threading.get_ident(),
    )
    token = _active_session.set(session)
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    finally:
        _active_session.reset(token)
        conn.close()


def _cache_fingerprint(family: str, *parts: str) -> str:
    """Stable SHA-256 over the exact inputs that produced one cache family."""
    payload = json.dumps(
        [family, *parts], ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# SQLite builds with the pre-2020 default SQLITE_MAX_VARIABLE_NUMBER=999
# reject a single `IN (?,?,...)` list sized to a real store's ~1.4k session
# ids. Stay well under that per query.
_SQL_IN_CHUNK_SIZE = 500


def _chunked(items: list[str], size: int = _SQL_IN_CHUNK_SIZE) -> list[list[str]]:
    """Split ``items`` into consecutive chunks of at most ``size`` elements."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def upsert(
    session_id: str,
    summary: str,
    source: str,
    project: str | None = None,
    prompt_version: int = 0,
    narrator_provider: str | None = None,
    narrator_model: str | None = None,
    narrator_fingerprint: str = "",
    evidence_fingerprint: str = "",
    observed_evidence_fingerprint: str = "",
) -> None:
    """Write or replace one session's cached summary.

    ``source`` accepts a legacy pre-#206 value (``record``/``auto``/
    ``fallback``/``skipped``) and silently normalizes it to its current name
    (see ``_LEGACY_SOURCE_ALIASES``) before storing. External callers write
    through this function directly, and a caller that has not picked up the
    rename must not silently lose the authority its ``record`` rows had —
    an un-normalized legacy value would no longer match ``SOURCE_PROVIDED``
    and would stop being treated as authoritative. Caller-defined values
    (e.g. ``"cloud:<branch>"``) are not in ``_LEGACY_SOURCE_ALIASES`` and are
    stored verbatim, unchanged.
    """
    if not session_id or not summary:
        return
    source = _LEGACY_SOURCE_ALIASES.get(source, source)
    if source == SOURCE_GENERATED and not evidence_fingerprint:
        # Direct/library writes without a prepared evidence basis remain
        # visible history, but must never masquerade as current evidence.
        evidence_fingerprint = LEGACY_UNKNOWN_EVIDENCE
    if source == SOURCE_GENERATED and not observed_evidence_fingerprint:
        observed_evidence_fingerprint = evidence_fingerprint
    with cache_session() as conn:
        conn.execute(
            """INSERT INTO session_summaries
               (session_id, summary, source, project, created_at, prompt_version,
                narrator_provider, narrator_model, narrator_fingerprint,
                evidence_fingerprint, observed_evidence_fingerprint)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET
                   summary = excluded.summary,
                   source = excluded.source,
                   project = excluded.project,
                   created_at = excluded.created_at,
                   prompt_version = excluded.prompt_version,
                   narrator_provider = excluded.narrator_provider,
                   narrator_model = excluded.narrator_model,
                   narrator_fingerprint = excluded.narrator_fingerprint,
                   evidence_fingerprint = excluded.evidence_fingerprint,
                   observed_evidence_fingerprint =
                       excluded.observed_evidence_fingerprint
               WHERE session_summaries.source <> ?
                  OR excluded.source = ?""",
            (session_id, summary.strip(), source, project, time.time(),
             prompt_version, narrator_provider, narrator_model,
             narrator_fingerprint, evidence_fingerprint,
             observed_evidence_fingerprint, SOURCE_PROVIDED, SOURCE_PROVIDED),
        )
        conn.commit()


def get(session_id: str) -> SessionSummary | None:
    with cache_session() as conn:
        row = conn.execute(
            """SELECT session_id, summary, source, project, created_at,
                      prompt_version, narrator_provider, narrator_model,
                      narrator_fingerprint, evidence_fingerprint,
                      observed_evidence_fingerprint
               FROM session_summaries WHERE session_id = ?""",
            (session_id,),
        ).fetchone()
        return SessionSummary(*row) if row else None


def get_many(session_ids: list[str]) -> dict[str, SessionSummary]:
    if not session_ids:
        return {}
    result: dict[str, SessionSummary] = {}
    with cache_session() as conn:
        for chunk in _chunked(session_ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""SELECT session_id, summary, source, project, created_at,
                           prompt_version, narrator_provider, narrator_model,
                           narrator_fingerprint, evidence_fingerprint,
                           observed_evidence_fingerprint
                    FROM session_summaries WHERE session_id IN ({placeholders})""",
                chunk,
            ).fetchall()
            result.update({r[0]: SessionSummary(*r) for r in rows})
    return result


def recent_auto_timestamps(limit: int = 60) -> list[float]:
    """`created_at` of the most recent `generated` summaries, oldest first.

    Retained as a cache-inspection helper for callers; batch writes mean these
    row timestamps are not a reliable measure of narrator-call latency.
    """
    with cache_session() as conn:
        rows = conn.execute(
            """SELECT created_at FROM session_summaries
               WHERE source = ?
               ORDER BY created_at DESC LIMIT ?""",
            (SOURCE_GENERATED, limit),
        ).fetchall()
    return sorted(r[0] for r in rows)


def missing_ids(session_ids: list[str]) -> list[str]:
    if not session_ids:
        return []
    have = set(get_many(session_ids).keys())
    return [sid for sid in session_ids if sid not in have]


def _record_observed_evidence(observations: dict[str, str]) -> None:
    """Persist latest observations without changing summary history.

    In particular this never touches summary/source/created_at or the basis
    fingerprint, so a failed regeneration leaves the previous row intact and
    visibly stale.  Missing rows are deliberately ignored; their first
    successful/fallback write owns row creation.
    """
    if not observations:
        return
    with cache_session() as conn:
        conn.executemany(
            """UPDATE session_summaries
               SET observed_evidence_fingerprint = ?
               WHERE session_id = ? AND source <> ?""",
            [
                (fingerprint, session_id, SOURCE_PROVIDED)
                for session_id, fingerprint in observations.items()
            ],
        )
        conn.commit()


def resolve_transcript_path(sess) -> Path | None:
    """Locate the transcript backing a ``SessionStat``, whatever agent wrote it.

    Delegates to the session's provider, so this stays agent-agnostic — the
    on-disk layout of each agent lives in ``ccstory/providers/`` and nowhere
    else. Returns None when the transcript is gone (deleted, pruned worktree),
    which callers must treat as "skip", never as "empty conversation".

    One-shot convenience wrapper. Loops over many sessions should hold a
    ``providers.TranscriptResolver`` instead so provider indexes are built once.
    """
    from .providers import TranscriptResolver

    return TranscriptResolver().path_for(sess)


def _extract_excerpt(jsonl_path: Path, provider=None) -> tuple[str, str]:
    """Extract user-facing text excerpt for summarization. Returns (project, excerpt).

    Normal recap paths pass the registered provider, which owns its transcript
    format. The path-only fallback preserves older callers and recognizes the
    two formats shipped before the provider contract existed.
    """
    if provider is None:
        from .providers.claude import ClaudeCodeProvider
        from .providers.codex import CodexProvider
        from .providers.rollout_files import is_compressed

        if is_compressed(jsonl_path):  # only Codex compresses transcripts
            return CodexProvider().extract_excerpt(jsonl_path)
        provider = ClaudeCodeProvider(projects_dir=PROJECTS_DIR)
        try:
            with jsonl_path.open(encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record.get("payload"), dict):
                        provider = CodexProvider()
                    break
        except OSError:
            pass

    try:
        return provider.extract_excerpt(jsonl_path)
    except OSError:
        return jsonl_path.parent.name, ""


_PROMPT_TEMPLATE = """{language_directive}

Below is an excerpt of an AI coding-agent conversation (first/last user + assistant messages).

Write ONE sentence (max 18 words) summarizing what this session ACTUALLY DID — focus on outcomes, not process.

Good examples (English style; mirror this in whichever language you respond in):
- Refactored auth middleware to extract token validation into shared util
- Investigated TLS handshake failure on staging, traced to expired intermediate cert
- Drafted PR description for the v2 migration epic

Bad examples (don't do this):
- User asked X, the agent answered Y  (process, not outcome)
- A conversation about coding  (too vague)

Excerpt:
{excerpt}

Output only the one-sentence summary, no quotes, no prefix."""


SUMMARY_BATCH_SIZE = 40
SUMMARY_PROBE_BATCH_SIZE = 10
SUMMARY_MIN_BATCH_SIZE = 10
SUMMARY_BATCH_SLOW_SEC = 30
_SUMMARY_BATCH_EXCERPT_CHARS = 700
SUMMARY_OMISSION_RETRY_SIZE = 5


@dataclass(frozen=True)
class PreparedSummaryEvidence:
    """One session's private, bounded narrator input and cache identity."""

    session_id: str
    project: str
    excerpt: str
    bounded_evidence: str
    evidence_fingerprint: str


@dataclass
class SummaryBackfillPlan:
    """Reusable preflight shared by recap progress and the write path."""

    ids: list[str]
    existing: dict[str, SessionSummary]
    todo: list[str]
    prepared: dict[str, PreparedSummaryEvidence]
    unavailable: set[str]
    unavailable_summaries: dict[str, str]
    projects: dict[str, str]
    use_llm: bool
    force: bool


def _compact_batch_excerpt(excerpt: str, max_chars: int = _SUMMARY_BATCH_EXCERPT_CHARS) -> str:
    """Keep semantic endpoints within any positive batch character budget.

    Marker/separator overhead is subtracted before content allocation. The
    first user, latest user, and final assistant blocks share the remainder
    with weights 1:1:2, and every selected block receives a minimum allocation.
    The assistant is never dropped: if a very small budget cannot fit its
    marker, its body is compacted directly, still retaining the outcome tail.
    """
    if max_chars <= 0 or not excerpt:
        return ""

    blocks = parse_excerpt_blocks(excerpt)
    if not blocks:
        return compact_evidence_text(excerpt, max_chars)

    user_blocks = [(label, text) for label, text in blocks if label.startswith("USER")]
    assistant_blocks = [(label, text) for label, text in blocks if label == "ASSISTANT END"]
    selected: list[tuple[str, str]] = []
    if user_blocks:
        selected.append(user_blocks[0])
        if user_blocks[-1] != user_blocks[0]:
            selected.append(user_blocks[-1])
    if assistant_blocks:
        selected.append(assistant_blocks[-1])
    if not selected:
        return compact_evidence_text(excerpt, max_chars)

    def overhead(items: list[tuple[str, str]]) -> int:
        return (
            sum(len(f"[{label}]\n") for label, _text in items)
            + 2 * max(0, len(items) - 1)
        )

    def minimum_content(label: str, text: str) -> int:
        # Three characters let compact_evidence_text retain head, ellipsis,
        # and tail for an assistant response. User intent needs one character
        # before larger budgets are apportioned proportionally.
        return min(len(text), 3 if label == "ASSISTANT END" else 1)

    assistant = assistant_blocks[-1] if assistant_blocks else None
    while selected and (
        overhead(selected)
        + sum(minimum_content(label, text) for label, text in selected)
        > max_chars
    ):
        user_indexes = [
            index for index, (label, _text) in enumerate(selected)
            if label.startswith("USER")
        ]
        if user_indexes:
            # Drop the latest user first, then the first user. The final
            # assistant outcome remains the non-negotiable endpoint.
            selected.pop(user_indexes[-1])
            continue
        if assistant is not None:
            return compact_evidence_text(assistant[1], max_chars)
        return compact_evidence_text(selected[0][1], max_chars)

    if not selected:
        return compact_evidence_text(excerpt, max_chars)

    content_budget = max_chars - overhead(selected)
    allocations = [
        minimum_content(label, text) for label, text in selected
    ]
    remaining = content_budget - sum(allocations)
    weights = [2 if label == "ASSISTANT END" else 1 for label, _text in selected]
    total_weight = sum(weights)
    weighted_extra = [
        remaining * weight // total_weight for weight in weights
    ]
    for index, extra in enumerate(weighted_extra):
        capacity = len(selected[index][1]) - allocations[index]
        allocations[index] += min(extra, capacity)

    # Rounding or short blocks can leave budget unused. Give it to the final
    # assistant first, then to the user endpoints.
    remaining = content_budget - sum(allocations)
    priority = sorted(
        range(len(selected)),
        key=lambda index: selected[index][0] != "ASSISTANT END",
    )
    for index in priority:
        if remaining <= 0:
            break
        capacity = len(selected[index][1]) - allocations[index]
        extra = min(remaining, capacity)
        allocations[index] += extra
        remaining -= extra

    rendered = [
        f"[{label}]\n{compact_evidence_text(text, budget)}"
        for (label, text), budget in zip(selected, allocations)
    ]
    compacted = "\n\n".join(rendered)
    assert len(compacted) <= max_chars
    return compacted


def _summary_evidence_fingerprint(
    *, project: str, bounded_evidence: str, lane: str,
) -> str:
    """Hash one session's own narrator evidence, never its batch neighbors."""
    return _cache_fingerprint(
        "session-summary-evidence",
        f"policy={SUMMARY_EVIDENCE_POLICY_VERSION}",
        f"lane={lane}",
        f"project={project}",
        bounded_evidence,
    )


def _prepare_summary_evidence(
    session_id: str,
    project: str,
    excerpt: str,
    *,
    lane: str,
) -> PreparedSummaryEvidence:
    if lane == _SUMMARY_EVIDENCE_BATCH_LANE:
        bounded = _compact_batch_excerpt(excerpt)
    elif lane == _SUMMARY_EVIDENCE_SINGLE_LANE:
        bounded = excerpt[:8000]
    else:
        raise ValueError(f"unknown summary evidence lane: {lane}")
    return PreparedSummaryEvidence(
        session_id=session_id,
        project=project,
        excerpt=excerpt,
        bounded_evidence=bounded,
        evidence_fingerprint=_summary_evidence_fingerprint(
            project=project, bounded_evidence=bounded, lane=lane,
        ),
    )


_SUMMARY_BATCH_PROMPT = """{language_directive}

Below are excerpts from several AI coding-agent conversations. For EACH input
session, write one outcome-focused summary of what the session actually did.

Return exactly one JSON object per line, in the same order as the inputs:
{{"session_id":"the supplied id","summary":"one sentence, maximum 18 words"}}

Rules:
- Preserve every supplied session_id exactly. Never invent or omit an id.
- Describe outcomes, not the conversation process or a user request.
- Keep each summary between 4 and 200 characters.
- Output JSON lines only: no Markdown fence, array, explanation, or prefix.

Sessions:
{rows}"""


def claude_bin_available() -> bool:
    return shutil.which(CLAUDE_BIN) is not None


_flag_confirmed_broken = False


def run_claude_p(
    prompt: str,
    timeout: float,
    model: str = "sonnet",
    deadline: float | None = None,
) -> subprocess.CompletedProcess:
    """Run `claude -p --model <model> --output-format text <prompt>`, preferring
    `--no-session-persistence` so one-off summarization calls don't clutter
    the user's `claude --resume` list.

    Some Claude Code CLI versions silently no-op with that flag — exit 0,
    empty stdout (ccstory#52) — so on that exact signature we retry once
    without it, and remember it process-wide: a single `ccstory` run can
    call this dozens of times (once per session, per classification chunk,
    ...), and re-discovering a known-broken flag on every one of those
    calls would burn a wasted subprocess spawn each time. A real failure
    (non-zero exit) is returned as-is and does NOT mark the flag broken —
    callers keep their existing error handling.
    """
    global _flag_confirmed_broken
    base = [CLAUDE_BIN, "-p", "--model", model, "--output-format", "text"]

    def _remaining_timeout() -> float:
        if deadline is None:
            return timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(str(CLAUDE_BIN), timeout)
        # Absolute-deadline subtraction can round fractionally above the
        # caller's reservation.  The per-call budget remains a hard ceiling
        # for both the flagged attempt and its compatibility retry.
        return min(float(timeout), remaining)

    if not _flag_confirmed_broken:
        r = subprocess.run(
            [*base, "--no-session-persistence", prompt],
            capture_output=True, text=True,
            timeout=_remaining_timeout(), check=False,
        )
        if r.returncode != 0 or r.stdout.strip():
            return r
        _flag_confirmed_broken = True
    return subprocess.run(
        [*base, prompt],
        capture_output=True, text=True,
        timeout=_remaining_timeout(), check=False,
    )


def codex_bin_available() -> bool:
    return shutil.which(CODEX_BIN) is not None


def antigravity_bin_available() -> bool:
    return ANTIGRAVITY_BIN.is_file() and os.access(ANTIGRAVITY_BIN, os.X_OK)


def narrative_backend_available(backend: NarrativeBackend) -> bool:
    if backend.provider == "claude":
        return claude_bin_available()
    if backend.provider == "codex":
        return codex_bin_available()
    if backend.provider == "antigravity":
        return antigravity_bin_available()
    return False


def llm_available() -> bool:
    """Whether at least one configured narrator CLI is locally available."""
    return any(narrative_backend_available(backend) for backend in narrative_backends())


def _run_codex_p(
    prompt: str, timeout: int, model: str,
) -> subprocess.CompletedProcess:
    """Run Codex without persisting a source session or granting write access."""
    return subprocess.run(
        [
            CODEX_BIN, "exec", "--ephemeral", "--sandbox", "read-only",
            "--model", model, prompt,
        ],
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def _run_antigravity_p(
    prompt: str, timeout: float, model: str, effort: str,
    deadline: float | None = None,
) -> subprocess.CompletedProcess | None:
    """Run Antigravity prose generation with retries bounded by one deadline.

    The CLI runs in Default permission mode: it may not execute commands or
    write files, whatever the transcript text in the prompt asks for.
    """
    for attempt in range(3):
        attempt_timeout = max(timeout, 180)
        if deadline is not None:
            # The absolute-deadline subtraction may round fractionally above
            # the caller's reservation on platforms with a large monotonic
            # clock value.  Keep both bounds: the shared budget is hard, even
            # when floating-point cancellation adds a few femtoseconds.
            attempt_timeout = min(
                attempt_timeout, float(timeout), deadline - time.monotonic(),
            )
            if attempt_timeout <= 0:
                raise subprocess.TimeoutExpired(str(ANTIGRAVITY_BIN), timeout)
        result = subprocess.run(
            [
                str(ANTIGRAVITY_BIN), "-p", prompt, "--model", model,
                "--effort", effort, *ANTIGRAVITY_READ_ONLY_ARGS,
            ],
            capture_output=True, text=True, timeout=attempt_timeout, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result
        if attempt == 2:
            return result
        LOG.warning("antigravity narrative call failed; retrying (%d/3)", attempt + 1)
    return None


def run_llm_p(
    prompt: str,
    timeout: int,
    budget: NarrativeBudget | None = None,
    *,
    lane: str | None = None,
) -> NarrativeCall | None:
    """Run the configured local narrators in order until one returns prose.

    This dispatcher is shared by summaries, classification, init, aggregate,
    and comparison prose.  It never guesses a model: every configured backend
    carries one explicit model id, and a failed/unavailable provider simply
    advances to the next configured provider.
    """
    reservation = (
        budget.begin_call(timeout, lane=lane) if budget is not None else None
    )
    if budget is not None and reservation is None:
        return None
    started, allowed_timeout = reservation if reservation is not None else (
        time.monotonic(), float(timeout),
    )
    deadline = started + allowed_timeout if budget is not None else None
    timed_out = False
    for backend_index, backend in enumerate(narrative_backends()):
        if not narrative_backend_available(backend):
            continue
        remaining = allowed_timeout
        if deadline is not None:
            # Floating-point subtraction can produce a value fractionally
            # greater than the reservation (for example 45.00000000000003).
            # Never pass that excess to a subprocess: the batch deadline is a
            # hard responsiveness limit, not an approximate target.
            remaining = min(allowed_timeout, deadline - time.monotonic())
            if remaining <= 0:
                timed_out = True
                break
        try:
            provider_started = time.monotonic()
            if backend.provider == "claude":
                if deadline is None:
                    result = run_claude_p(prompt, remaining, backend.model)
                else:
                    result = run_claude_p(
                        prompt, remaining, backend.model, deadline=deadline,
                    )
            elif backend.provider == "codex":
                result = _run_codex_p(prompt, remaining, backend.model)
            else:
                result = _run_antigravity_p(
                    prompt, remaining, backend.model, backend.effort or "low",
                    deadline=deadline,
                )
        except subprocess.TimeoutExpired:
            timed_out = True
            if budget is not None:
                budget.record_provider_attempt(
                    backend.provider, backend.model, outcome="timed_out",
                    fallback=backend_index > 0,
                    elapsed_sec=time.monotonic() - provider_started,
                )
            LOG.warning("%s narrative call reached its deadline", backend.provider)
            break
        except (subprocess.SubprocessError, OSError) as exc:
            if budget is not None:
                budget.record_provider_attempt(
                    backend.provider, backend.model, outcome="error",
                    fallback=backend_index > 0,
                    elapsed_sec=time.monotonic() - provider_started,
                )
            LOG.warning("%s narrative call errored: %s", backend.provider, exc)
            continue
        if result is not None and result.returncode == 0 and result.stdout.strip():
            if budget is not None:
                budget.record_provider_attempt(
                    backend.provider, backend.model, outcome="success",
                    fallback=backend_index > 0,
                    elapsed_sec=time.monotonic() - provider_started,
                )
                budget.finish_call(started, timed_out=timed_out, success=True)
            return NarrativeCall(result.stdout, backend.provider, backend.model)
        if budget is not None:
            budget.record_provider_attempt(
                backend.provider, backend.model, outcome="failed",
                fallback=backend_index > 0,
                elapsed_sec=time.monotonic() - provider_started,
            )
        stderr = result.stderr.strip()[:200] if result is not None else "no result"
        LOG.warning("%s narrative call failed: %s", backend.provider, stderr)
    if budget is not None:
        budget.finish_call(started, timed_out=timed_out)
    return None


def _run_budgeted_llm_p(
    prompt: str, timeout: int, budget: NarrativeBudget | None, *, lane: str,
) -> NarrativeCall | None:
    """Run one caller-labelled lane without breaking the old monkeypatch seam."""
    if budget is None:
        return run_llm_p(prompt, timeout)
    # Keep ``lane`` on the budget context rather than forwarding a new keyword
    # into every old wrapper/test double of ``run_llm_p``.
    with budget.lane(lane):
        return run_llm_p(prompt, timeout, budget=budget)


def summarize_via_claude_p(excerpt: str, timeout: int = 60) -> NarrativeCall | None:
    """Call the selected local narrator to summarize. Returns None on failure.

    Uses subprocess so we draw on the selected CLI's signed-in plan quota.
    No API key, no cost to ccstory.
    """
    if not excerpt.strip():
        return None
    if not llm_available():
        return None
    prompt = _PROMPT_TEMPLATE.format(
        excerpt=excerpt[:8000], language_directive=language_directive(),
    )
    try:
        call = run_llm_p(prompt, timeout)
        if call is None:
            return None
        out = call.stdout.strip().split("\n", 1)[0].strip().strip('"').strip("'")
        if len(out) < 4 or len(out) > 200:
            return None
        return NarrativeCall(out, call.provider, call.model)
    except (subprocess.SubprocessError, OSError) as e:
        LOG.warning("narrative backend errored: %s", e)
        return None


def _parse_batch_summaries(text: str, requested_ids: set[str]) -> dict[str, str]:
    """Accept only valid JSONL summaries for requested session ids.

    A batch narrator has more opportunity to omit or hallucinate ids than the
    old one-session request. Keep the cache fail-closed: malformed rows and
    unknown ids are ignored, so callers can fall back only those sessions.
    """
    parsed: dict[str, str] = {}
    cleaned = text.strip()
    for fence in ("```json", "```JSON", "```"):
        cleaned = cleaned.replace(fence, "")
    for line in cleaned.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        session_id = row.get("session_id")
        summary = row.get("summary")
        if not isinstance(session_id, str) or session_id not in requested_ids:
            continue
        if not isinstance(summary, str):
            continue
        summary = " ".join(summary.split()).strip().strip('"').strip("'")
        if 4 <= len(summary) <= 200:
            parsed[session_id] = summary
    return parsed


def summarize_sessions_via_llm_batch(
    items: list[tuple[str, str, str]],
    *,
    timeout: int = 120,
    batch_size: int = SUMMARY_BATCH_SIZE,
    budget: NarrativeBudget | None = None,
    on_chunk_complete: Callable[[int, int], None] | None = None,
    evidence_prepared: bool = False,
) -> dict[str, NarrativeCall]:
    """Generate per-session prose in bounded batches.

    ``items`` is ``[(session_id, project, excerpt)]``.  Internal prepared-plan
    callers set ``evidence_prepared=True`` and pass the already-bounded exact
    evidence whose fingerprint was observed; direct callers retain the legacy
    raw-excerpt convenience.  The returned mapping is intentionally sparse: a
    model omission, malformed JSON, or failed batch does not manufacture a
    cache entry. ``backfill_for_sessions`` owns the existing per-session
    fallback policy for those cases.
    """
    if not items or not llm_available():
        return {}
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    out: dict[str, NarrativeCall] = {}
    chunk_index = 0
    start = 0
    current_batch_size = min(SUMMARY_PROBE_BATCH_SIZE, batch_size)
    while start < len(items):
        if budget is not None and budget.remaining_sec() <= 0:
            budget.stopped_reason = "budget_exhausted"
            requested_count = min(current_batch_size, len(items) - start)
            budget.record_batch(
                "session_summaries", chunk_index + 1, chunk_index + 1, 0,
                outcome="budget_exhausted",
                requested_count=requested_count,
                valid_count=0,
                unresolved_count=requested_count,
                elapsed_sec=0.0,
            )
            break
        chunk_index += 1
        chunk = items[start:start + current_batch_size]
        def make_prompt(prompt_chunk: list[tuple[str, str, str]]) -> str:
            rows = "\n\n".join(
                f"[session_id={session_id}; project={project}]\n"
                f"{excerpt if evidence_prepared else _compact_batch_excerpt(excerpt)}"
                for session_id, project, excerpt in prompt_chunk
            )
            return _SUMMARY_BATCH_PROMPT.format(
                language_directive=language_directive(), rows=rows,
            )

        prompt = make_prompt(chunk)
        primary_started = time.monotonic()
        try:
            call = _run_budgeted_llm_p(
                prompt, timeout, budget, lane="session_summaries",
            )
        except (subprocess.SubprocessError, OSError) as exc:
            LOG.warning("batch session summarization errored: %s", exc)
            call = None
        primary_elapsed = time.monotonic() - primary_started
        primary_valid_count = 0
        primary_outcome = "failed"
        if call is not None:
            requested_ids = {session_id for session_id, _, _ in chunk}
            parsed = _parse_batch_summaries(call.stdout, requested_ids)
            primary_valid_count = len(parsed)
            if primary_valid_count == len(chunk):
                primary_outcome = "completed"
            elif primary_valid_count:
                primary_outcome = "partial"
            else:
                primary_outcome = "empty"
            for session_id, summary in parsed.items():
                out[session_id] = NarrativeCall(
                    summary, call.provider, call.model,
                )
            missing = [item for item in chunk if item[0] not in parsed]
            if missing:
                # A retry is deliberately smaller than the failed primary
                # chunk.  For a one-item primary chunk no non-empty strict
                # subset exists, so the omission remains fail-closed.
                retry_limit = min(
                    SUMMARY_OMISSION_RETRY_SIZE,
                    max(0, len(chunk) // 2),
                    max(0, len(chunk) - 1),
                )
                retry_chunk = missing[:retry_limit]
                if retry_chunk:
                    retry_call: NarrativeCall | None = None
                    retry_parsed: dict[str, str] = {}
                    retry_elapsed = 0.0
                    retry_outcome = "failed"
                    retry_budget_exhausted = (
                        budget is not None and budget.remaining_sec() <= 0
                    )
                    if not retry_budget_exhausted:
                        retry_started = time.monotonic()
                        try:
                            retry_call = _run_budgeted_llm_p(
                                make_prompt(retry_chunk), timeout, budget,
                                lane="session_summaries_retry",
                            )
                        except (subprocess.SubprocessError, OSError) as exc:
                            LOG.warning("batch omission retry errored: %s", exc)
                        retry_elapsed = time.monotonic() - retry_started
                    if retry_call is not None:
                        retry_ids = {
                            session_id for session_id, _, _ in retry_chunk
                        }
                        # Parse exactly once, then use only validated requested
                        # rows for both cache writes and trace outcome/counts.
                        retry_parsed = _parse_batch_summaries(
                            retry_call.stdout, retry_ids,
                        )
                        recovered_count = len(retry_parsed)
                        if recovered_count == len(retry_chunk):
                            retry_outcome = "recovered"
                        elif recovered_count:
                            retry_outcome = "partial"
                        else:
                            retry_outcome = "empty"
                        for session_id, summary in retry_parsed.items():
                            out[session_id] = NarrativeCall(
                                summary, retry_call.provider, retry_call.model,
                            )
                    elif retry_budget_exhausted or (
                        budget is not None
                        and budget.stopped_reason == "budget_exhausted"
                        and budget.remaining_sec() <= 0
                    ):
                        retry_outcome = "budget_exhausted"
                        if budget is not None:
                            budget.stopped_reason = "budget_exhausted"
                    recovered_count = len(retry_parsed)
                    if budget is not None:
                        budget.record_batch(
                            "session_summaries_retry", chunk_index, chunk_index,
                            len(retry_chunk),
                            outcome=retry_outcome,
                            requested_count=len(retry_chunk),
                            valid_count=recovered_count,
                            recovered_count=recovered_count,
                            untried_count=len(missing) - len(retry_chunk),
                            unresolved_count=len(missing) - recovered_count,
                            elapsed_sec=retry_elapsed,
                        )
        # Probe first, then react to current-model speed without assuming
        # linear token latency. Failed or slow chunks shrink the next request;
        # a quick probe grows toward the normal 40-session ceiling.
        if call is None or primary_elapsed >= SUMMARY_BATCH_SLOW_SEC:
            current_batch_size = max(SUMMARY_MIN_BATCH_SIZE, current_batch_size // 2)
        elif current_batch_size < batch_size:
            current_batch_size = min(batch_size, current_batch_size * 2)
        start += len(chunk)
        if budget is not None:
            remaining = len(items) - start
            projected_total = chunk_index + (
                (remaining + current_batch_size - 1) // current_batch_size
            )
            budget.record_batch(
                "session_summaries", chunk_index, projected_total, len(chunk),
                outcome=primary_outcome,
                requested_count=len(chunk),
                valid_count=primary_valid_count,
                unresolved_count=len(chunk) - primary_valid_count,
                elapsed_sec=primary_elapsed,
            )
        if on_chunk_complete is not None:
            remaining = len(items) - start
            projected_total = chunk_index + (
                (remaining + current_batch_size - 1) // current_batch_size
            )
            on_chunk_complete(chunk_index, projected_total)
    return out


def _fallback_narrative(excerpt: str) -> str:
    """Zero-cost first → last user-message narrative.

    A single-message session keeps the old 120-character fallback.  With
    multiple messages, showing both endpoints gives the reader a cheap hint
    of the session's arc without spending a local narrator call (#70).
    ``_extract_excerpt`` inserts bracketed role markers (plus an optional
    ``...`` sentinel), so parse those markers rather than splitting on blank
    lines that may legitimately occur inside a message.
    """
    if not excerpt:
        return ""

    user_msgs = [
        text
        for role, text in parse_excerpt_blocks(excerpt)
        if role.startswith("USER")
    ]

    # Be defensive for direct callers that pass an unmarked string.
    if not user_msgs:
        return " ".join(excerpt.split())[:120]
    if len(user_msgs) == 1:
        return user_msgs[0][:120]
    return f"{user_msgs[0][:60]} → {user_msgs[-1][:60]}"


def _needs_llm(
    existing: SessionSummary | None,
    force: bool = False,
    observed_evidence_fingerprint: str | None = None,
) -> bool:
    """Whether a session should be (re)sent to the configured narrator.

    - missing               → yes (never summarized)
    - source == provided    → no  (externally supplied and authoritative,
                              even under force)
    - source == no_evidence → only when usable evidence is now observed
    - source == extracted   → yes (Layer 0: upgrade the instant extraction
                              to a generated summary)
    - source == generated   → only if `force`, or its prompt_version is
                              behind PROMPT_VERSION (Layer 1: refresh when
                              the prompt — or the model it's tuned for — has
                              improved), or the exact bounded evidence
                              changed / is legacy-unknown
    """
    if existing is None:
        return True
    if existing.source == SOURCE_PROVIDED:
        return False
    if existing.source == SOURCE_NO_EVIDENCE:
        return bool(
            observed_evidence_fingerprint
            and observed_evidence_fingerprint != EVIDENCE_UNAVAILABLE
        )
    if existing.source == SOURCE_EXTRACTED:
        return observed_evidence_fingerprint != EVIDENCE_UNAVAILABLE
    if existing.source != SOURCE_GENERATED:
        return False
    if observed_evidence_fingerprint == EVIDENCE_UNAVAILABLE:
        return False
    if force:
        return True
    return (
        (existing.prompt_version or 0) < PROMPT_VERSION
        or existing.narrator_fingerprint != narrative_config_fingerprint()
        or existing.evidence_fingerprint == LEGACY_UNKNOWN_EVIDENCE
        or (
            observed_evidence_fingerprint is not None
            and existing.evidence_fingerprint != observed_evidence_fingerprint
        )
    )


def _order_backfill_candidates(
    candidates: list[str],
    by_id: dict,
    existing: dict,
) -> list[str]:
    """Order narrator work by the sampling plan, not by encounter order.

    Before this, ``candidates`` arrived in whatever order the providers were
    registered and the filesystem enumerated their transcripts. When the
    narrator budget ran out mid-run — which is the normal case on a large
    window — that arbitrary order silently decided whose work got prose and
    whose got a local fallback. A user with one alphabetically-late project
    could watch it never get summarized, for no reason they could see.

    Every candidate is still attempted; only the order changes (#188 0.8-F:
    "budget exhaustion may change how many rows finish, but never which
    provider/filesystem order gets priority"). Sessions the plan kept for a
    *coverage* reason go first, so an exhausted budget still leaves every
    provider, project, and local day represented; the rest follow in the
    plan's own deterministic order.
    """

    from .sampling import REASON_BUDGET_FILL, plan_for_sessions

    if len(candidates) < 2:
        return candidates

    plan = plan_for_sessions([by_id[sid] for sid in candidates], existing)
    rank = {sid: index for index, sid in enumerate(plan.ordered_ids)}

    def sort_key(sid: str) -> tuple[int, int, str]:
        # Every reason code except the plain capacity fill is a coverage
        # reason — provider/project/day top pick, or a salience hint.
        reasons = plan.reasons.get(sid, ())
        covered = any(reason != REASON_BUDGET_FILL for reason in reasons)
        # A candidate the plan never saw sorts last but stays deterministic
        # via its id, so it is delayed rather than dropped.
        return (0 if covered else 1, rank.get(sid, len(rank)), sid)

    return sorted(candidates, key=sort_key)


def prepare_backfill_plan(
    sessions: list,
    *,
    use_llm: bool = False,
    force: bool = False,
) -> SummaryBackfillPlan:
    """Extract selected evidence once, observe it, then decide narrator work.

    LLM runs inspect every non-provided session in the selected window so a
    growing transcript can invalidate an otherwise-good generated row.
    Normal non-LLM runs preserve their cheap cache behavior and inspect only
    missing rows.  Observation is committed before ``todo`` is computed, so a
    later failure or budget stop still leaves honest stale provenance.

    Existing rows are resolved through the identity seam rather than a raw
    ``get_many`` on session ids.  A boundary-clipped window slice caches under
    its own evidence identity, so a plain lookup would not see the
    authoritative ``provided`` row stored against the physical session — and
    the narrator would then regenerate over work the user has already
    described.  Writes still target the evidence identity, so a provided row
    is never overwritten.
    """
    from .session_identity import evidence_session_id, resolve_session_summaries

    by_id = {}
    for session in sessions:
        sid = evidence_session_id(session)
        if sid:
            by_id[sid] = session
    ids = list(by_id)
    existing = resolve_session_summaries(sessions)
    if use_llm:
        candidates = [
            sid for sid in ids
            if existing.get(sid) is None or existing[sid].source != SOURCE_PROVIDED
        ]
    else:
        candidates = [sid for sid in ids if existing.get(sid) is None]

    candidates = _order_backfill_candidates(candidates, by_id, existing)

    from .providers import TranscriptResolver

    resolver = TranscriptResolver()
    prepared: dict[str, PreparedSummaryEvidence] = {}
    unavailable: set[str] = set()
    unavailable_summaries: dict[str, str] = {}
    projects: dict[str, str] = {}
    observations: dict[str, str] = {}
    lane = _SUMMARY_EVIDENCE_BATCH_LANE if use_llm else _SUMMARY_EVIDENCE_SINGLE_LANE
    for sid in candidates:
        sess = by_id[sid]
        projects[sid] = str(getattr(sess, "project", "") or "")
        if getattr(sess, "boundary_clipped", False):
            # Fail closed for a window slice: its physical transcript also
            # contains turns from outside the window, so reading it here would
            # produce a summary describing work the report is not reporting.
            # Only bounded evidence a provider proved for this window is
            # eligible, and until the 0.8-D adapters supply it, "none" is the
            # honest answer rather than an unbounded excerpt.
            project = projects[sid]
            excerpt = str(
                getattr(getattr(sess, "evidence", None), "excerpt", "") or ""
            )
            if not excerpt:
                unavailable.add(sid)
                unavailable_summaries[sid] = "(no bounded window evidence)"
                if sid in existing:
                    observations[sid] = EVIDENCE_UNAVAILABLE
                continue
        else:
            jsonl_path = resolver.path_for(sess)
            if jsonl_path is None:
                unavailable.add(sid)
                unavailable_summaries[sid] = "(jsonl not found)"
                if sid in existing:
                    observations[sid] = EVIDENCE_UNAVAILABLE
                continue
            provider = resolver.provider_for(sess)
            project, excerpt = _extract_excerpt(jsonl_path, provider=provider)
        projects[sid] = project
        if not excerpt:
            unavailable.add(sid)
            unavailable_summaries[sid] = "(no meaningful conversation)"
            if sid in existing:
                observations[sid] = EVIDENCE_UNAVAILABLE
            continue
        item = _prepare_summary_evidence(
            sid, project, excerpt, lane=lane,
        )
        prepared[sid] = item
        if sid in existing:
            observations[sid] = item.evidence_fingerprint

    if use_llm:
        _record_observed_evidence(observations)
        existing = resolve_session_summaries(sessions)
        todo = []
        for sid in candidates:
            current = existing.get(sid)
            item = prepared.get(sid)
            if current is None:
                todo.append(sid)
            elif item is not None and _needs_llm(
                current, force, item.evidence_fingerprint,
            ):
                todo.append(sid)
    else:
        todo = candidates

    return SummaryBackfillPlan(
        ids=ids,
        existing=existing,
        todo=todo,
        prepared=prepared,
        unavailable=unavailable,
        unavailable_summaries=unavailable_summaries,
        projects=projects,
        use_llm=use_llm,
        force=force,
    )


def summarize_session(
    session_id: str,
    jsonl_path: Path,
    use_llm: bool = False,
    force: bool = False,
    provider=None,
) -> SessionSummary | None:
    """Idempotent: returns the cached entry unless it needs (re)generation.

    Default (`use_llm=False`) never calls the LLM — it returns any cached
    entry untouched, else writes an instant first/last-user-message
    extraction (`source=SOURCE_EXTRACTED`).

    With `use_llm=True` the cache becomes *upgradable*: an `extracted` row is
    promoted to `generated`, and a stale `generated` row (older
    `prompt_version`, or any when `force=True`) is regenerated. An
    up-to-date `generated` row is returned as-is so we never re-burn
    `claude -p`. Regeneration is non-destructive — if `claude -p` fails, the
    existing summary is kept rather than downgraded to an extraction.
    """
    existing = get(session_id)
    if not use_llm:
        if existing:
            return existing
    elif existing and existing.source == SOURCE_PROVIDED:
        return existing

    project, excerpt = _extract_excerpt(jsonl_path, provider=provider)
    if not excerpt:
        # Nothing usable to summarize now — observe that fact without
        # clobbering any prior row or its original timestamp/basis.
        if use_llm and existing:
            _record_observed_evidence({session_id: EVIDENCE_UNAVAILABLE})
            return get(session_id)
        if existing:
            return existing
        upsert(
            session_id, "(no meaningful conversation)", SOURCE_NO_EVIDENCE,
            project=project,
        )
        return get(session_id)
    if use_llm:
        prepared = _prepare_summary_evidence(
            session_id, project, excerpt, lane=_SUMMARY_EVIDENCE_SINGLE_LANE,
        )
        if existing:
            _record_observed_evidence(
                {session_id: prepared.evidence_fingerprint},
            )
            existing = get(session_id)
        if existing and not _needs_llm(
            existing, force, prepared.evidence_fingerprint,
        ):
            return existing
        call = summarize_via_claude_p(prepared.bounded_evidence)
        # Compatibility with callers that monkeypatch the old helper to a
        # plain string; production always returns NarrativeCall.
        if isinstance(call, str):
            call = NarrativeCall(call, "claude", "sonnet")
        if call:
            upsert(
                session_id, call.stdout, SOURCE_GENERATED, project=project,
                prompt_version=PROMPT_VERSION,
                narrator_provider=call.provider,
                narrator_model=call.model,
                narrator_fingerprint=narrative_config_fingerprint(),
                evidence_fingerprint=prepared.evidence_fingerprint,
                observed_evidence_fingerprint=prepared.evidence_fingerprint,
            )
            return get(session_id)
        # A narrator failure never rewrites prior history.  Its observed
        # fingerprint already makes a changed generated row visibly stale.
        if existing:
            return existing
    upsert(
        session_id, _fallback_narrative(excerpt), SOURCE_EXTRACTED,
        project=project,
    )
    return get(session_id)


_OVERALL_PROMPT = """{language_directive}

Below is a breakdown of every AI coding-agent session in a single time window, grouped by category. Each line under a category is one session's one-line summary.

Reframe the period around the user's WORK THEMES, NOT a category-by-category log. Merge the categories into 2-4 work themes reflecting what the user worked toward (fold tool-building categories into one "build" theme; keep investing research its own theme). Lead with the theme that took the most time.

For EACH theme write a block with TWO parts:
1) A SHORT bold header (ONE line): the CONCRETE thing achieved this period AND its payoff (what it now enables). Specific enough to identify THIS week alone, NEVER a generic progress arc reusable for any week. BANNED header styles (generic arcs reusable for ANY week): "laid the foundation", "now live", "from firefighting to foundation", "single-fix to platform", "X 從單點修復邁向地基層", "走向平台化", "全面收斂", "全面補強", "紀律收斂", "可信度全面補強", "維運全面收斂". Abstract progress-verbs used AS the payoff — 「收斂」「全面補強」「全面強化」「補強」「(全面)提升」— are BANNED: the payoff must be a concrete capability or result you can point to, never a process word. If a real version shipped (e.g. "ccstory v0.4.2"), name it. NO issue/PR numbers.
2) Then 1-3 bullet points (each line starts with "- "): one concrete thing done, phrased as an outcome, not a pile of technical nouns. Use the minimum that covers the theme — most themes need 1-2 bullets; write a 3rd only when there's a genuinely distinct third outcome, never by splitting one outcome into parts to hit the cap.

Concrete header examples (mirror this specificity in the response language):
- Good: "fomo-kernel 現金流與多幣別帳本落地，portfolio 首次能算真實成本基礎"
- Good: "ccstory v0.4.2 發版，週報改吃 record-claude 敘事管線"
- Bad (abstract, reusable any week): "投資決策引擎從單點修復邁向地基層落地"
- Bad (abstract progress-verb as payoff): "個人系統維運全面收斂，工具鏈可信度全面補強"

Rules:
- 2-4 themes total. Header = the key concrete win + its payoff, specific to THIS week. Bullets carry the supporting detail.
- 1-3 bullets per theme — don't pad to 3 by default; a theme with one clear outcome gets one bullet. NO issue/PR/commit numbers anywhere (no "#162", no "closes #31"); those live in a separate table. Name qualitative outcomes.
- Ground every claim in the summaries. Never invent a version or outcome. If a theme has no clear "before", just state the concrete win and its payoff; do not fabricate a before/after.

Period: {period}
Categories (hours): {category_summary}

Session breakdown by category:
{breakdown}

Output only the theme blocks (bold header + bullet lines) — no preamble, no quotes, no fences."""

OVERALL_KEY = "__overall__"

# Character budgets for the narrator prompts below. These were previously
# applied as an undocumented `[:N]` slice on the *joined* string, which made
# selection a side effect of whatever order the caller happened to assemble
# its sessions in: everything past the cut vanished, so a quiet project or a
# late-scanned provider could never reach the narrator no matter how
# significant its work was. They are now explicit budgets that whole items
# are fitted into (#188 0.8-F).
AGGREGATE_CHAR_BUDGET = 6000
COMPARISON_CHAR_BUDGET = 3000


def fit_within_char_budget(
    items: list[tuple[str, str]],
    budget: int,
    *,
    per_item_overhead: int = 0,
) -> list[tuple[str, str]]:
    """Keep as many whole ``(id, text)`` items as ``budget`` allows, in order.

    An item that does not fit is **skipped and the scan continues** to later
    items (#188 step 8); it is never truncated, and one oversized item never
    hides everything behind it. That is the entire difference from the
    `[:N]` prefix slice this replaces: a prefix cut is silently positional,
    whereas skipping is a decision about one item that leaves the rest of the
    population reachable.

    ``per_item_overhead`` accounts for the prompt scaffolding each item
    carries (a ``"- "`` bullet and a newline, say), so the budget describes
    the text the narrator actually receives rather than the payload alone.

    This runs even when a caller has already applied a ``SamplingPlan``: the
    plan budgets on ``evidence_chars`` — the summary text itself — while the
    prompt adds scaffolding per item, so this is the backstop that keeps the
    real prompt inside the real budget. For a caller that passes no plan it
    is also the only bound, which is why it must stay deterministic rather
    than depending on iteration order.
    """

    kept: list[tuple[str, str]] = []
    remaining = budget
    for internal_id, text in items:
        cost = len(text) + per_item_overhead
        if cost > remaining:
            continue
        kept.append((internal_id, text))
        remaining -= cost
    return kept


def _sampling_policy_fingerprint(plan: "SamplingPlan | None") -> str:
    """Name the sampling policy that chose a prompt's representatives.

    Folded into every aggregate cache fingerprint so a policy change rotates
    the cached narrative even when the resulting prompt text happens to be
    identical. Without it, bumping ``sampling.POLICY_VERSION`` could leave a
    row cached under the old policy looking valid forever.

    ``"none"`` for an unplanned caller is deliberately a distinct value from
    any real version: falling back to plain budget fitting is itself a
    selection policy, and a row produced under it must not be reused once a
    plan starts being supplied.
    """

    if plan is None:
        return "sampling-policy:none"
    return f"sampling-policy:{plan.policy_version}"


def _select_for_prompt(
    items_by_category: dict[str, list[tuple[str, str]]],
    category_order: list[str],
    *,
    plan: "SamplingPlan | None",
    budget: int,
    per_item_overhead: int,
) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """Choose which ``(id, summary)`` pairs reach a category-grouped prompt.

    Flattens the categories into one population because the budget is one
    budget: fitting each category separately would hand the largest category
    the whole allowance and starve the rest, which is the same positional
    bias the prefix slice had, only rotated.

    With a ``plan``, order comes from the plan — deterministic regardless of
    how the caller assembled its list. Without one, the caller's own order is
    preserved and only the budget bounds it. Either way the result is
    regrouped by category so the prompt's structure is unchanged.

    ``sampling`` is imported here rather than at module scope: it imports
    ``SessionSummary`` from this module, so a top-level import would form a
    cycle — the same reason ``session_identity`` defers its import of
    ``SOURCE_PROVIDED``.
    """

    from .sampling import select_representatives

    category_by_id: dict[str, str] = {}
    flattened: list[tuple[str, str]] = []
    for category in category_order:
        for internal_id, summary in items_by_category.get(category) or []:
            category_by_id[internal_id] = category
            flattened.append((internal_id, summary))

    if plan is not None:
        flattened = select_representatives(flattened, plan)
    fitted = fit_within_char_budget(
        flattened, budget, per_item_overhead=per_item_overhead,
    )

    grouped: dict[str, list[tuple[str, str]]] = {}
    for internal_id, summary in fitted:
        grouped.setdefault(category_by_id[internal_id], []).append(
            (internal_id, summary)
        )
    return grouped, [internal_id for internal_id, _ in fitted]


def synthesize_overall_for_period(
    period_key: str,
    category_hours: list[tuple[str, float]],
    sessions_by_category: dict[str, list[tuple[str, str]]],
    force_refresh: bool = False,
    timeout: int = 90,
    budget: NarrativeBudget | None = None,
    plan: "SamplingPlan | None" = None,
) -> str | None:
    """Synthesize the overall work-theme narrative for the whole period.

    `category_hours` is `[(category, hours), ...]` already sorted from
    largest to smallest. `sessions_by_category` is `{category:
    [(session_id, summary), ...]}` — only sessions with a real summary
    should be passed in.

    `plan` is the caller's `SamplingPlan` over the same population. Only the
    sessions it selected reach the narrator, in the plan's order. The plan
    has to be built by the caller rather than here: a `SamplingPlan` weighs
    provider, project, local day and activity, and this function only ever
    receives `(id, summary)` pairs — none of those dimensions survive the
    hand-off. Without a plan, selection falls back to fitting whole items
    into `AGGREGATE_CHAR_BUDGET` in the caller's own order, which is bounded
    and deterministic but has no coverage guarantee.

    Cache key: (period_key, "__overall__"). Reuses the period_aggregates
    table; invalidates when the *selected* session ids differ. A population
    that grows without changing which sessions represent it stays a cache
    hit, which is the point of making selection explicit — but the sampling
    policy version is folded into the input fingerprint, so a policy change
    that would reshuffle representatives still rotates the row.
    Returns None on LLM failure or empty input.
    """
    if not any(sessions_by_category.values()):
        return None

    selected_by_category, selected_ids = _select_for_prompt(
        sessions_by_category,
        [cat for cat, _ in category_hours],
        plan=plan,
        budget=AGGREGATE_CHAR_BUDGET,
        # "  - " plus the newline joining it to the next bullet.
        per_item_overhead=5,
    )
    if not selected_ids:
        return None
    # Sorted so the cached row identifies *which* sessions were represented,
    # independent of the order the plan happened to present them in — the
    # prompt text itself already carries the order, via input_fingerprint.
    cache_ids = sorted(selected_ids)

    cat_hours_line = ", ".join(
        f"{cat} {hrs:.1f}h" for cat, hrs in category_hours if hrs > 0
    ) or "(none)"
    breakdown_blocks: list[str] = []
    for cat, _ in category_hours:
        items = selected_by_category.get(cat) or []
        if not items:
            continue
        bullets = "\n".join(f"  - {summary}" for _, summary in items)
        breakdown_blocks.append(f"{cat}:\n{bullets}")
    breakdown = "\n\n".join(breakdown_blocks)
    prompt = _OVERALL_PROMPT.format(
        language_directive=language_directive(),
        period=period_key,
        category_summary=cat_hours_line,
        breakdown=breakdown,
    )
    # The fingerprint hashes a variant with hours coarsened to whole hours
    # (#121): the primary flow runs ccstory from inside a live Claude Code
    # session, so the active window's hours creep between any two reruns —
    # at 0.1h precision the overall cache effectively never hit for the
    # current week/month, re-burning a ~90s claude -p call per rerun. Sub-
    # hour drift now stays a hit; the prompt the LLM sees keeps 0.1h.
    fp_hours_line = ", ".join(
        f"{cat} {int(round(hrs))}h" for cat, hrs in category_hours if hrs > 0
    ) or "(none)"
    input_fingerprint = _cache_fingerprint(
        "period-overall",
        _OVERALL_PROMPT.format(
            language_directive=language_directive(),
            period=period_key,
            category_summary=fp_hours_line,
            breakdown=breakdown,
        ),
        narrative_config_fingerprint(),
        _sampling_policy_fingerprint(plan),
    )

    with cache_session() as conn:
        cur = conn.execute(
            "SELECT summary, session_ids, input_fingerprint "
            "FROM period_aggregates "
            "WHERE period_key = ? AND category = ?",
            (period_key, OVERALL_KEY),
        ).fetchone()
        cached_ids = cur[1].split(",") if cur else []
        if (
            cur
            and not force_refresh
            and cached_ids == cache_ids
            and cur[2] == input_fingerprint
        ):
            return cur[0]

    if not llm_available():
        return None

    call = _run_budgeted_llm_p(prompt, timeout, budget, lane="overall")
    if call is None:
        return None
    narrative = call.stdout.strip().strip('"').strip("'")
    if len(narrative) < 10:
        return None

    with cache_session() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO period_aggregates
               (period_key, category, summary, session_ids, created_at,
                input_fingerprint, narrator_provider, narrator_model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (period_key, OVERALL_KEY, narrative,
             ",".join(cache_ids), time.time(), input_fingerprint,
             call.provider, call.model),
        )
        conn.commit()
    return narrative


_CATEGORY_PROMPT = """{language_directive}

Below are one-line summaries of every AI coding-agent session in the "{category}" category for one time window ({count} sessions).

Write a short synthesis of what the user did in THIS category over the period, in two parts:
1) ONE header line (max 20 words): the main thread, phrased as a narrative hook — not a flat category label.
2) Then 2-4 bullet points (each line starts with "- ", max 20 words each): concrete outcomes or decisions, in order of importance. Include incidents and security issues even when they are not the dominant theme.

Style:
- Concrete nouns (tickers, file names, tools) beat generic verbs.
- Synthesize; do NOT enumerate every session.
- No markdown bold, no fences, no quotes on the header line.
- One blank line between the header and the bullets; no blank lines between bullets.

Sessions:
{bullets}

Output the header line + bullets only — no preamble, no prefix, no fences."""


def synthesize_category_for_period(
    period_key: str,
    category: str,
    session_ids: list[str],
    summaries: list[str],
    force_refresh: bool = False,
    timeout: int = 90,
    budget: NarrativeBudget | None = None,
    plan: "SamplingPlan | None" = None,
) -> str | None:
    """Synthesize a header + 2-4 bullets narrative for ONE category in a period (#57).

    `plan` is the caller's `SamplingPlan` over the whole window; only the
    sessions it selected within this category reach the narrator, in plan
    order. Without a plan, whole items are fitted into
    `AGGREGATE_CHAR_BUDGET` in the caller's order — bounded and
    deterministic, but with no coverage guarantee. See
    `synthesize_overall_for_period` for why the plan cannot be built here.

    Cache key: (period_key, category) in the same period_aggregates table
    the overall narrative uses — OVERALL_KEY ("__overall__") is reserved,
    so a user bucket by that name is skipped rather than colliding.
    Invalidates when the category's *selected* session-id set differs, with
    the sampling policy version folded into the input fingerprint.
    Returns None on LLM failure or empty input — never blocks the report.
    """
    if not session_ids or not summaries or category == OVERALL_KEY:
        return None

    selected_by_category, selected_ids = _select_for_prompt(
        {category: list(zip(session_ids, summaries))},
        [category],
        plan=plan,
        budget=AGGREGATE_CHAR_BUDGET,
        # "- " plus the newline joining it to the next bullet.
        per_item_overhead=3,
    )
    selected = selected_by_category.get(category) or []
    if not selected:
        return None
    ids_sorted = sorted(selected_ids)

    bullets = "\n".join(f"- {summary}" for _, summary in selected)
    prompt = _CATEGORY_PROMPT.format(
        language_directive=language_directive(),
        category=category,
        count=len(selected),
        bullets=bullets,
    )
    input_fingerprint = _cache_fingerprint(
        "period-category",
        prompt,
        narrative_config_fingerprint(),
        _sampling_policy_fingerprint(plan),
    )

    with cache_session() as conn:
        cur = conn.execute(
            "SELECT summary, session_ids, input_fingerprint "
            "FROM period_aggregates "
            "WHERE period_key = ? AND category = ?",
            (period_key, category),
        ).fetchone()
        cached_ids = cur[1].split(",") if cur else []
        if (
            cur
            and not force_refresh
            and cached_ids == ids_sorted
            and cur[2] == input_fingerprint
        ):
            return cur[0]

    if not llm_available():
        return None

    call = _run_budgeted_llm_p(prompt, timeout, budget, lane="category")
    if call is None:
        return None
    narrative = call.stdout.strip().strip('"').strip("'")
    if len(narrative) < 10:
        return None

    with cache_session() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO period_aggregates
               (period_key, category, summary, session_ids, created_at,
                input_fingerprint, narrator_provider, narrator_model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (period_key, category, narrative,
             ",".join(ids_sorted), time.time(), input_fingerprint,
             call.provider, call.model),
        )
        conn.commit()
    return narrative


def get_overall_narrative(period_key: str) -> str | None:
    """Return cached overall narrative for a period, if any."""
    with cache_session() as conn:
        row = conn.execute(
            "SELECT summary FROM period_aggregates "
            "WHERE period_key = ? AND category = ?",
            (period_key, OVERALL_KEY),
        ).fetchone()
        return row[0] if row else None


def get_period_narrative_provenance(
    period_key: str, category: str = OVERALL_KEY,
) -> dict[str, str] | None:
    """Return recorded provider/model for one cached period narrative."""
    with cache_session() as conn:
        row = conn.execute(
            "SELECT narrator_provider, narrator_model FROM period_aggregates "
            "WHERE period_key = ? AND category = ?",
            (period_key, category),
        ).fetchone()
        if not row or not row[0] or not row[1]:
            return None
        return {"provider": row[0], "model": row[1]}


def get_comparison_narrative_provenance(
    current_key: str, previous_key: str,
) -> dict[str, str] | None:
    """Return recorded provider/model for one cached comparison narrative."""
    with cache_session() as conn:
        row = conn.execute(
            "SELECT narrator_provider, narrator_model FROM comparison_narratives "
            "WHERE current_key = ? AND previous_key = ?",
            (current_key, previous_key),
        ).fetchone()
        if not row or not row[0] or not row[1]:
            return None
        return {"provider": row[0], "model": row[1]}


def invalidate_period_aggregates(period_key: str | None = None) -> int:
    """Wipe per-period aggregate narratives so they regenerate next run.

    Pass `period_key` to clear one window only; `None` clears all. Returns
    the number of rows deleted. Callers: rule changes (any bucket assignment
    shift invalidates the prior aggregate prose), `--refresh`.
    """
    with cache_session() as conn:
        if period_key is None:
            cur = conn.execute("DELETE FROM period_aggregates")
        else:
            cur = conn.execute(
                "DELETE FROM period_aggregates WHERE period_key = ?",
                (period_key,),
            )
        deleted = cur.rowcount or 0
        conn.commit()
        return deleted


def invalidate_content_buckets(session_ids: list[str] | None = None) -> int:
    """Wipe content-classification cache so sessions get re-classified.

    Pass a session_id list to scope the invalidation; `None` clears all rows.
    Returns the number of rows deleted. Callers: `--refresh` (scoped to the
    sessions in the current window) and `--refresh-all`.
    """
    with cache_session() as conn:
        if session_ids is None:
            cur = conn.execute("DELETE FROM session_content_buckets")
        elif not session_ids:
            return 0
        else:
            placeholders = ",".join("?" for _ in session_ids)
            cur = conn.execute(
                f"DELETE FROM session_content_buckets "
                f"WHERE session_id IN ({placeholders})",
                session_ids,
            )
        deleted = cur.rowcount or 0
        conn.commit()
        return deleted


def invalidate_comparison_narratives() -> int:
    """Wipe all cross-period comparison narratives. Any cached prose was
    written against the old bucket assignment, so a rule change makes it
    stale even if the underlying session ids didn't move.
    """
    with cache_session() as conn:
        cur = conn.execute("DELETE FROM comparison_narratives")
        deleted = cur.rowcount or 0
        conn.commit()
        return deleted


_COMPARISON_PROMPT = """{language_directive}

Below are session one-line summaries from two consecutive time windows for one user's AI coding-agent work, plus the per-bucket time deltas.

Write ONE OR TWO sentences (max 50 words) describing how the user's focus SHIFTED between the previous window and the current one. Focus on:
- What dominated each window
- The biggest shift (which bucket grew or shrank most, and what replaced it)
- Concrete content where possible (don't just say "more coding"; say what kind of coding)

Good example (English style; mirror this in whichever language you respond in):
- Investment work dropped 40% as Cambricon coverage wrapped up; ccstory plugin packaging took its place, explaining the coding swing.

Avoid:
- Listing numbers (the table above already has them)
- "More X, less Y" without context
- More than 2 sentences

PER-BUCKET TIME DELTA (current − previous, in hours):
{deltas}

PREVIOUS window ({previous_label}):
{previous_summaries}

CURRENT window ({current_label}):
{current_summaries}

Output the synthesized prose only — no quotes, no prefix, no fences."""


def _comparison_signature(
    current_summaries: list[tuple[str, str]],
    previous_summaries: list[tuple[str, str]],
    deltas: list[tuple[str, float, float]] | None = None,
) -> str:
    """Stable hash of both windows' (id, summary) pairs and the delta block.

    Including the summary content prevents the cache from returning a stale
    narrative when a session's summary is refreshed (e.g. via --force-refresh
    on session_summarizer) without its id changing.
    """
    cur = sorted(current_summaries)
    prev = sorted(previous_summaries)
    delta_part = sorted(deltas or [])
    h = hashlib.sha256()
    h.update(repr(cur).encode())
    h.update(b"|")
    h.update(repr(prev).encode())
    h.update(b"|")
    h.update(repr(delta_part).encode())
    return h.hexdigest()[:16]


def synthesize_comparison(
    current_key: str,
    previous_key: str,
    current_summaries: list[tuple[str, str]],
    previous_summaries: list[tuple[str, str]],
    deltas: list[tuple[str, float, float]] | None = None,
    force_refresh: bool = False,
    timeout: int = 90,
    budget: NarrativeBudget | None = None,
    current_plan: "SamplingPlan | None" = None,
    previous_plan: "SamplingPlan | None" = None,
) -> str | None:
    """Cross-period prose synthesis. ~50-word delta narrative.

    `current_summaries` / `previous_summaries` are `[(session_id, summary), ...]`
    lists. `deltas` is an optional `[(category, current_min, previous_min), ...]`
    list passed into the prompt so the model can ground the "biggest shift"
    claim on real numbers rather than inferring from summary text.

    Each side takes its **own** plan, because each side is its own
    population: the two windows have different sessions, and a plan built
    over one cannot say which sessions represent the other. Each side is
    then fitted into `COMPARISON_CHAR_BUDGET` independently so a busy
    current window cannot crowd out the previous window it is being compared
    against — the failure mode a single shared budget would introduce.

    The cache key is `(current_key, previous_key)`; the cached row is
    invalidated when the signature (hash of both id+summary sets and the
    delta block) changes — so adding new sessions, refreshing summaries,
    or shifting bucket allocations all trigger regeneration.

    Returns the narrative string, or None on claude -p failure / absent
    summaries.
    """
    if not current_summaries or not previous_summaries:
        return None

    def _select(
        items: list[tuple[str, str]], plan: "SamplingPlan | None",
    ) -> list[tuple[str, str]]:
        grouped, _ids = _select_for_prompt(
            {"side": items},
            ["side"],
            plan=plan,
            budget=COMPARISON_CHAR_BUDGET,
            # "- " plus the newline joining it to the next bullet.
            per_item_overhead=3,
        )
        return grouped.get("side") or []

    current_summaries = _select(current_summaries, current_plan)
    previous_summaries = _select(previous_summaries, previous_plan)
    if not current_summaries or not previous_summaries:
        return None

    def _fmt(items: list[tuple[str, str]]) -> str:
        return "\n".join(f"- {s}" for _, s in items)

    def _fmt_deltas(items: list[tuple[str, float, float]] | None) -> str:
        if not items:
            return "(no per-bucket breakdown provided)"
        lines = []
        for cat, cur_min, prev_min in items:
            delta_h = (cur_min - prev_min) / 60.0
            lines.append(
                f"- {cat}: {prev_min/60:.1f}h → {cur_min/60:.1f}h "
                f"({delta_h:+.1f}h)"
            )
        return "\n".join(lines)

    prompt = _COMPARISON_PROMPT.format(
        language_directive=language_directive(),
        previous_label=previous_key,
        current_label=current_key,
        deltas=_fmt_deltas(deltas),
        previous_summaries=_fmt(previous_summaries),
        current_summaries=_fmt(current_summaries),
    )
    # The signature now hashes the *selected* pairs, so a window that grows
    # without changing which sessions represent it stays a cache hit.
    sig = _comparison_signature(current_summaries, previous_summaries, deltas)
    input_fingerprint = _cache_fingerprint(
        "period-comparison",
        prompt,
        narrative_config_fingerprint(),
        _sampling_policy_fingerprint(current_plan),
        _sampling_policy_fingerprint(previous_plan),
    )

    with cache_session() as conn:
        cur = conn.execute(
            "SELECT narrative, signature, input_fingerprint "
            "FROM comparison_narratives "
            "WHERE current_key = ? AND previous_key = ?",
            (current_key, previous_key),
        ).fetchone()
        if (
            cur
            and not force_refresh
            and cur[1] == sig
            and cur[2] == input_fingerprint
        ):
            return cur[0]

    if not llm_available():
        return None

    call = _run_budgeted_llm_p(prompt, timeout, budget, lane="comparison")
    if call is None:
        return None
    narrative = call.stdout.strip().strip('"').strip("'")
    if len(narrative) < 10:
        return None

    with cache_session() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO comparison_narratives
               (current_key, previous_key, signature, narrative, created_at,
                input_fingerprint, narrator_provider, narrator_model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (current_key, previous_key, sig, narrative, time.time(),
             input_fingerprint, call.provider, call.model),
        )
        conn.commit()
    return narrative


_CONTENT_CLASSIFY_PROMPT = """You are categorizing AI coding-agent sessions by their CONTENT (not just folder name).

Preferred bucket vocabulary (from this user's config — prefer these names so the report stays aligned with the user's mental model):
{category_context}

Buckets already assigned earlier in this run or recovered from the compatible cache:
{already_used_buckets}

Pick from the preferred vocabulary when a session reasonably fits. Only introduce a NEW bucket name if multiple sessions clearly share a theme that none of the preferred buckets cover. Keep spelling exactly consistent across rows. Keep the total bucket vocabulary small (≤ 6).

For each session below, output ONE JSON object per line, with keys:
- session_id (the EXACT id string shown)
- bucket (a category name)

Sessions:
{rows}

Output ONLY the JSON lines, no prose, no fences, one object per line."""


# Default vocabulary handed to the LLM when the user has no `[categories]`.
# Mirrors the 4 named defaults documented in `init_categories._INIT_PROMPT`
# so the init path and content path advertise the same source-of-truth.
_DEFAULT_VOCAB_BLOCK = (
    "- coding: software projects (apps, CLIs, libraries, infra, dashboards)\n"
    "- investment: stock / portfolio / trading / equity research\n"
    "- writing: blogs, newsletters, posts, drafts, essays, docs\n"
    "- other: scratch, sandbox, experiments, anything that doesn't fit above"
)
_DEFAULT_BUCKET_NAMES = frozenset({"coding", "investment", "writing", "other"})
MAX_CONTENT_BUCKETS = 6
# Maximum number of new proposed content bucket names accepted per run.
# Solves issue #120 leak 2: when a user already has >= 6 configured categories,
# per-run headroom still allows inventing new names with sufficient evidence.
# MAX_CONTENT_BUCKETS remains the floor shared by all users; headroom is growth
# space added above it.
NEW_BUCKET_HEADROOM = 2
CONTENT_CLASSIFIER_POLICY_VERSION = 4


def _normalize_bucket_name(raw: object) -> str | None:
    """Normalize a model-proposed bucket while rejecting unsafe cache values."""
    if not isinstance(raw, str):
        return None
    normalized = " ".join(raw.strip().lower().split())
    if not normalized or len(normalized) > 60:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in normalized):
        return None
    return normalized


def _build_category_vocabulary() -> tuple[str, set[str]]:
    """Return the rendered prompt context and normalized preferred names."""
    # Local import avoids a module-load dependency and keeps monkeypatching
    # CONFIG_PATH effective in tests.
    from .categorizer import list_user_categories
    cats = list_user_categories()
    if not cats:
        return _DEFAULT_VOCAB_BLOCK, set(_DEFAULT_BUCKET_NAMES)
    lines: list[str] = []
    names: set[str] = set()
    for bucket in sorted(cats):
        kws = cats[bucket]
        normalized = _normalize_bucket_name(bucket)
        if not kws or normalized is None:
            continue
        lines.append(f"- {bucket}: project leaves {', '.join(kws)}")
        names.add(normalized)
    if not lines:
        return _DEFAULT_VOCAB_BLOCK, set(_DEFAULT_BUCKET_NAMES)
    return "\n".join(lines), names


def _build_category_context() -> str:
    """Render the user's `[categories]` (or the default 4-bucket vocab) as a
    prompt block for `_CONTENT_CLASSIFY_PROMPT`.

    Read at format-time so config edits take effect on the next run without
    a process restart. Falls back to `_DEFAULT_VOCAB_BLOCK` when the user
    has no `[categories]` table — same vocabulary `init` advertises, so the
    two LLM paths never publish parallel bucket names (issue #62).
    """
    return _build_category_vocabulary()[0]


def _content_classification_fingerprint(category_context: str | None = None) -> str:
    """Fingerprint prompt policy plus the user's effective category config."""
    context = (
        category_context
        if category_context is not None
        else _build_category_context()
    )
    return _cache_fingerprint(
        "content-classification",
        str(CONTENT_CLASSIFIER_POLICY_VERSION),
        str(MAX_CONTENT_BUCKETS),
        _CONTENT_CLASSIFY_PROMPT,
        context,
        narrative_config_fingerprint(),
    )


def _classify_cache_get_many(
    session_ids: list[str],
    input_fingerprint: str | None = None,
) -> dict[str, str]:
    if not session_ids:
        return {}
    fingerprint = input_fingerprint or _content_classification_fingerprint()
    result: dict[str, str] = {}
    with cache_session() as conn:
        for chunk in _chunked(session_ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT session_id, bucket FROM session_content_buckets "
                f"WHERE session_id IN ({placeholders}) "
                f"AND input_fingerprint = ?",
                [*chunk, fingerprint],
            ).fetchall()
            result.update({sid: bucket for sid, bucket in rows})
    return result


def _classify_cache_upsert_many(
    items: dict[str, str],
    input_fingerprint: str | None = None,
) -> None:
    if not items:
        return
    fingerprint = input_fingerprint or _content_classification_fingerprint()
    with cache_session() as conn:
        now = time.time()
        conn.executemany(
            """INSERT OR REPLACE INTO session_content_buckets
               (session_id, bucket, created_at, input_fingerprint)
               VALUES (?, ?, ?, ?)""",
            [(sid, b, now, fingerprint) for sid, b in items.items()],
        )
        conn.commit()


def _parse_classification_lines(text: str) -> dict[str, str]:
    """Parse claude's JSON-lines output. Tolerate fences, blank lines."""
    out: dict[str, str] = {}
    cleaned = text.strip()
    for fence in ("```json", "```JSON", "```"):
        cleaned = cleaned.replace(fence, "")
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = obj.get("session_id")
        bucket = _normalize_bucket_name(obj.get("bucket"))
        if isinstance(sid, str) and bucket is not None:
            out[sid] = bucket
    return out


def _validated_chunk_buckets(
    parsed: dict[str, str],
    chunk_ids: list[str],
    accepted_buckets: set[str],
    bucket_limit: int,
    proposed_bucket_counts: dict[str, int] | None = None,
) -> dict[str, str]:
    """Accept only requested rows and enforce the run-wide vocabulary cap."""
    requested = set(chunk_ids)
    if proposed_bucket_counts is None:
        proposed_bucket_counts = {}

    for sid, bucket in parsed.items():
        if sid in requested and bucket not in accepted_buckets:
            proposed_bucket_counts[bucket] = proposed_bucket_counts.get(bucket, 0) + 1

    fresh: dict[str, str] = {}
    for sid in chunk_ids:
        bucket = parsed.get(sid)
        if bucket is None:
            continue
        if bucket not in accepted_buckets:
            # Issue #120 Leak 3: proposed_bucket_counts is accumulated across
            # chunks by the caller (classify_sessions_by_content). A bucket
            # proposed across multiple chunks eventually reaches threshold 2
            # in later chunks. Note: we deliberately do not perform a second
            # pass to retroactively rescue rows dropped in earlier chunks.
            if proposed_bucket_counts.get(bucket, 0) < 2:
                LOG.warning(
                    "dropping one-off content bucket %r for %s", bucket, sid,
                )
                continue
            if len(accepted_buckets) >= bucket_limit:
                LOG.warning(
                    "dropping content bucket %r for %s: vocabulary limit %d",
                    bucket, sid, bucket_limit,
                )
                continue
            accepted_buckets.add(bucket)
        fresh[sid] = bucket
    return fresh


def classify_sessions_by_content(
    items: list[tuple[str, str, str]],
    force_refresh: bool = False,
    timeout: int = 120,
    batch_size: int = 80,
    budget: NarrativeBudget | None = None,
    on_chunk_complete: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Batch-classify sessions by content.

    `items` is `[(session_id, project_leaf, summary), ...]`. Returns
    `{session_id: bucket}` for everything successfully classified (cached
    or freshly inferred). Sessions absent from the result fell through
    every path (cache miss + claude unavailable / parse failure).

    Caches each successful classification in `session_content_buckets`
    so subsequent runs hit zero claude -p calls for already-seen sessions.

    Sends pending sessions to `claude -p` in chunks of `batch_size` so a
    period with more than `batch_size` uncached sessions does not silently
    leave the tail folder-classified.

    ``on_chunk_complete`` (optional) is called after each LLM chunk
    finishes (success or failure) as ``cb(chunks_done, total_chunks)``.
    Callers wire this into a ``console.status`` so the user sees
    something like ``Running batch LLM… (2/3)`` for 200-session windows
    instead of an opaque spinner (issue #75).
    """
    if not items:
        return {}

    sids = [sid for sid, _, _ in items]
    category_context, preferred_buckets = _build_category_vocabulary()
    input_fingerprint = _content_classification_fingerprint(category_context)
    cached = (
        _classify_cache_get_many(sids, input_fingerprint)
        if not force_refresh
        else {}
    )

    pending = [(sid, leaf, summ) for sid, leaf, summ in items if sid not in cached]
    if not pending or not llm_available():
        return cached

    combined = dict(cached)
    total_chunks = (len(pending) + batch_size - 1) // batch_size
    # The preferred/configured names count toward the global cap even before
    # the model uses them. Compatible cached values seed the carry-forward so
    # a partial-cache run keeps the same vocabulary as its earlier sessions.
    accepted_buckets = set(preferred_buckets) | set(cached.values())
    used_buckets = set(cached.values())
    bucket_limit = max(MAX_CONTENT_BUCKETS, len(accepted_buckets) + NEW_BUCKET_HEADROOM)
    proposed_bucket_counts: dict[str, int] = {}
    # Local import, same reason as _build_category_vocabulary's: avoids a
    # module-load cycle and keeps CONFIG_PATH monkeypatching effective.
    from .categorizer import load_settings
    drop_fallback = load_settings().get("default_bucket", "coding")

    for chunk_idx, chunk_start in enumerate(
        range(0, len(pending), batch_size), start=1,
    ):
        if budget is not None and budget.remaining_sec() <= 0:
            budget.stopped_reason = "budget_exhausted"
            budget.record_batch(
                "content_classification", chunk_idx, total_chunks, 0,
                outcome="budget_exhausted",
            )
            break
        chunk = pending[chunk_start:chunk_start + batch_size]
        rows = "\n".join(
            f"[{sid}] folder: {leaf} | summary: {summ[:200]}"
            for sid, leaf, summ in chunk
        )
        prompt = _CONTENT_CLASSIFY_PROMPT.format(
            rows=rows,
            category_context=category_context,
            already_used_buckets=(
                ", ".join(sorted(used_buckets)) if used_buckets else "(none yet)"
            ),
        )
        fresh: dict[str, str] = {}
        try:
            call = _run_budgeted_llm_p(
                prompt, timeout, budget, lane="content_classification",
            )
            if call is not None:
                parsed = _parse_classification_lines(call.stdout)
                # Validate ids and vocabulary before anything reaches SQLite.
                chunk_ids = [sid for sid, _, _ in chunk]
                fresh = _validated_chunk_buckets(
                    parsed, chunk_ids, accepted_buckets, bucket_limit, proposed_bucket_counts,
                )
                # Negative-cache validation drops (#120): these sids DID get
                # an answer from the model, but the bucket was rejected
                # (one-off name, or the vocabulary cap). Without a cache row
                # they re-enter `pending` and re-burn a claude -p chunk on
                # every future run, forever. Caching them at the fallback
                # bucket bounds the cost; the row carries the current
                # input_fingerprint, so any config/vocab change rotates the
                # fingerprint and re-opens their shot at a real bucket.
                # Model omissions and parse failures stay uncached on
                # purpose — those are transient, and retrying them is
                # correct.
                dropped = [
                    sid for sid in chunk_ids
                    if parsed.get(sid) is not None and sid not in fresh
                ]
                for sid in dropped:
                    fresh[sid] = drop_fallback
            else:
                LOG.warning(
                    "content-classify failed (chunk %d-%d): no backend returned prose",
                    chunk_start, chunk_start + len(chunk),
                )
        except (subprocess.SubprocessError, OSError) as e:
            LOG.warning("content-classify errored: %s", e)

        # Upsert + accumulate (no-op on empty fresh); always fire the
        # progress callback so a failed chunk still advances the counter.
        _classify_cache_upsert_many(fresh, input_fingerprint)
        combined.update(fresh)
        used_buckets.update(fresh.values())
        if budget is not None:
            budget.record_batch(
                "content_classification", chunk_idx, total_chunks, len(chunk),
            )
        if on_chunk_complete is not None:
            on_chunk_complete(chunk_idx, total_chunks)

    return combined


def backfill_for_sessions(
    sessions: list,
    on_progress=None,
    use_llm: bool = False,
    force: bool = False,
    batch_size: int = SUMMARY_BATCH_SIZE,
    budget: NarrativeBudget | None = None,
    on_chunk_complete: Callable[[int, int], None] | None = None,
    prepared_plan: SummaryBackfillPlan | None = None,
) -> dict:
    """Summarize sessions that are missing or, under `use_llm`, stale.

    `sessions` is a list of objects with `.session_id` and `.project` attrs.
    `use_llm=False` (default) only summarizes never-seen sessions with the
    instant first/last-user-message extraction. `use_llm=True` additionally
    upgrades `extracted` rows to `generated` and regenerates stale
    `generated` rows (older prompt_version, or every in-window `generated`
    when `force=True`) in bounded batch narrator calls. ``on_chunk_complete``
    receives completed/total LLM batches; ``on_progress`` remains a
    per-session completion callback.
    Returns {"summarized": N, "fallback": F, "skipped": M, "already": K,
             "regenerated": R}.
    """
    plan = prepared_plan or prepare_backfill_plan(
        sessions, use_llm=use_llm, force=force,
    )
    if plan.use_llm != use_llm or plan.force != force:
        raise ValueError("prepared summary plan does not match backfill options")
    ids = plan.ids
    existing = plan.existing
    todo = plan.todo
    regenerated = 0
    summarized = fallback = skipped = 0
    prepared_items = [
        plan.prepared[sid] for sid in todo if sid in plan.prepared
    ]
    for sid in todo:
        if sid not in plan.unavailable:
            continue
        if existing.get(sid) is None:
            # A path miss and an empty transcript share public unavailable
            # provenance; neither is evidence suitable for a narrator call.
            upsert(
                sid, plan.unavailable_summaries[sid], SOURCE_NO_EVIDENCE,
                project=plan.projects.get(sid),
            )
        skipped += 1

    if not use_llm:
        for item in prepared_items:
            upsert(
                item.session_id,
                _fallback_narrative(item.excerpt),
                SOURCE_EXTRACTED,
                project=item.project,
            )
            fallback += 1
        generated: dict[str, NarrativeCall] = {}
    else:
        generated = summarize_sessions_via_llm_batch(
            [
                (item.session_id, item.project, item.bounded_evidence)
                for item in prepared_items
            ],
            batch_size=batch_size,
            budget=budget,
            on_chunk_complete=on_chunk_complete,
            evidence_prepared=True,
        )

    for item in prepared_items if use_llm else []:
        sid = item.session_id
        call = generated.get(sid)
        if call is not None:
            upsert(
                sid, call.stdout, SOURCE_GENERATED, project=item.project,
                prompt_version=PROMPT_VERSION,
                narrator_provider=call.provider,
                narrator_model=call.model,
                narrator_fingerprint=narrative_config_fingerprint(),
                evidence_fingerprint=item.evidence_fingerprint,
                observed_evidence_fingerprint=item.evidence_fingerprint,
            )
            summarized += 1
            if existing.get(sid) is not None:
                regenerated += 1
            continue
        # Failure/omission/budget exhaustion preserves every field of an old
        # row except the already-recorded observation.  New rows alone receive
        # a local fallback.
        old = existing.get(sid)
        if old is not None:
            if old.source == SOURCE_EXTRACTED:
                fallback += 1
            elif old.source == SOURCE_NO_EVIDENCE:
                skipped += 1
            continue
        upsert(
            sid, _fallback_narrative(item.excerpt), SOURCE_EXTRACTED,
            project=item.project,
        )
        fallback += 1

    if on_progress:
        results = get_many(todo)
        for i, sid in enumerate(todo, start=1):
            result = results.get(sid)
            on_progress(i, len(todo), sid, result.source if result else "fail")
    return {
        "summarized": summarized,
        "fallback": fallback,
        "skipped": skipped,
        "already": len(ids) - len(todo),
        "regenerated": regenerated,
    }
