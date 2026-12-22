# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic async tests for Round 4 hybrid retrieval & OR-keyword search."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from aiohttp import web
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from pipecat_claude_mem import ClaudeMemMemoryService
from pipecat_claude_mem.decisions import (
    extract_subject,
    filter_worker_or_observations,
    hybrid_recall,
    query_tokens,
    recall_decisions,
)


async def _push_context(
    service: ClaudeMemMemoryService,
    messages: list[dict[str, Any]],
) -> list[Any]:
    context = LLMContext(messages=messages)
    down, _ = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    assert down[0].context is context
    return context.get_messages()


class _FakeOrWorker:
    def __init__(self) -> None:
        self.search_requests: list[dict[str, str]] = []
        self.search_response: dict[str, Any] = {"observations": []}
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/api/search", self._handle_search)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle_search(self, request: web.Request) -> web.Response:
        self.search_requests.append(dict(request.query))
        return web.json_response(self.search_response)


async def test_mixed_freeform_notes_including_bare_imperative(tmp_path: Path):
    svc = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "freeform.sqlite3",
    )
    await svc.add_memory("Use PostgreSQL")
    await svc.add_memory(
        "We picked PostgreSQL-16 for Atlas transactional storage.",
        title="Atlas database rationale",
    )
    await svc.add_memory(
        "Switched Atlas webhook retries to backoff-5s after Monday's 502 spike."
    )
    await svc.add_memory("Standup note: onboarding checklist link moved to wiki.")

    # Paraphrase query matching bare free-form + rationale
    msgs_db = await _push_context(
        svc,
        [{"role": "user", "content": "What relational store did we pick for Atlas?"}],
    )
    assert len(msgs_db) == 2
    assert "PostgreSQL" in msgs_db[1]["content"]
    assert "onboarding checklist" not in msgs_db[1]["content"]

    # Free-form operational note recall
    svc2 = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "freeform.sqlite3",
    )
    msgs_retry = await _push_context(
        svc2,
        [{"role": "user", "content": "What backoff do Atlas webhook retries use?"}],
    )
    assert len(msgs_retry) == 2
    assert "backoff-5s" in msgs_retry[1]["content"]


async def test_multi_revision_chain_and_two_step_prior_disambiguation(tmp_path: Path):
    records = [
        {"id": 1, "title": "q1", "text": "Our Atlas queue is Copper."},
        {"id": 2, "title": "q2", "text": "Our Atlas queue is now Amber."},
        {"id": 3, "title": "q3", "text": "Our Atlas queue is now Violet."},
        {"id": 4, "title": "q4", "text": "Our Atlas queue is now Cobalt."},
        {"id": 5, "title": "q5", "text": "Our Atlas queue is now Green."},
        {"id": 6, "title": "noise", "text": "Sprint demo scheduled for Thursday afternoon."},
    ]

    # Current query returns strictly the latest revision (1 item)
    cur = hybrid_recall(records, "What is our current Atlas queue?", project="ws-atlas")
    assert [r["id"] for r in cur] == [5]
    assert "Green" in cur[0]["text"]

    # Prior query without anchor returns [4, 5] (2-step chronological pair)
    prev = hybrid_recall(
        records,
        "What was the previous Atlas queue?",
        project="ws-atlas",
    )
    assert [r["id"] for r in prev] == [4, 5]
    assert "Cobalt" in prev[0]["text"]
    assert "Green" in prev[1]["text"]

    # Anchored prior query ("before switching to Violet") returns [2, 3]
    anchored = hybrid_recall(
        records,
        "What was our Atlas queue before switching to Violet?",
        project="ws-atlas",
    )
    assert [r["id"] for r in anchored] == [2, 3]
    assert "Amber" in anchored[0]["text"]
    assert "Violet" in anchored[1]["text"]

    # Dotted version chain support (3.13 -> 1.12 -> 0.8 -> 2.4)
    ver_records = [
        {"id": 10, "title": "v1", "text": "Our runtime target is 3.13."},
        {"id": 11, "title": "v2", "text": "Our runtime target is now 1.12."},
        {"id": 12, "title": "v3", "text": "Our runtime target is now 0.8."},
        {"id": 13, "title": "v4", "text": "Our runtime target is now 2.4."},
    ]
    assert extract_subject("Our runtime target is now 0.8.") == "runtime target"
    ver_pair = hybrid_recall(
        ver_records,
        "Which runtime target did we use before switching to 0.8?",
    )
    assert [r["id"] for r in ver_pair] == [11, 12]
    assert "1.12" in ver_pair[0]["text"]

    # Legacy recall_decisions preserves single-item contract while local service
    # falls back cleanly to 2-step pair on anchored "before switching to X" queries.
    history = [r["text"] for r in records[:5]]
    assert recall_decisions(history, "What was the previous Atlas queue?") == (
        "Our Atlas queue is now Cobalt.",
    )
    svc = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "chain.sqlite3",
    )
    for r in records:
        await svc.add_memory(r["text"], title=r["title"])

    msgs = await _push_context(
        svc,
        [
            {
                "role": "user",
                "content": "What was our Atlas queue before switching to Violet?",
            }
        ],
    )
    assert len(msgs) == 2
    injected = msgs[1]["content"]
    assert "Amber" in injected
    assert "Violet" in injected
    assert injected.index("Amber") < injected.index("Violet")


async def test_sixty_plus_notes_ws_common_abstention_floor():
    records: list[dict[str, Any]] = [
        {"id": 1, "title": "Atlas queue", "text": "Our Atlas queue is Copper."},
        {"id": 2, "title": "Atlas queue", "text": "Our Atlas queue is now Amber."},
        {"id": 3, "title": "Atlas queue", "text": "Our Atlas queue is now Teal."},
        {"id": 4, "title": "Atlas queue", "text": "Our Atlas queue is now Cobalt."},
        {"id": 5, "title": "Atlas queue", "text": "Our Atlas queue is now Green."},
    ]
    # Add 60 generic workspace notes; "atlas" appears in 15 (> 65 // 6 = 10)
    for idx in range(6, 66):
        prefix = "Atlas " if idx <= 15 else ""
        records.append(
            {
                "id": idx,
                "title": f"{prefix}note {idx}",
                "text": f"{prefix}standup item {idx}: reviewed routine backlog triage.",
            }
        )

    # Absent topic mentioning workspace name "Atlas" must abstain ([])
    absent = hybrid_recall(
        records,
        "What is our Atlas billing currency?",
        project="ws-atlas",
    )
    assert absent == []

    # Real tracked topic still resolves to latest 5th revision
    active = hybrid_recall(
        records,
        "What is our current Atlas queue?",
        project="ws-atlas",
    )
    assert [r["id"] for r in active] == [5]
    assert "Green" in active[0]["text"]


async def test_local_embed_fn_paraphrase_and_absent_abstention(tmp_path: Path):
    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "telemetry" in low or "clickhouse" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "billing" in low or "currency" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return vecs

    svc = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "embed.sqlite3",
        embed_fn=fake_embed,
    )
    await svc.add_memory("ClickHouse-Cloud handles structured trace ingestion.")

    # Zero surface overlap, matched via embed_fn cosine >= 0.68
    hit_msgs = await _push_context(
        svc,
        [{"role": "user", "content": "Which telemetry system is active?"}],
    )
    assert len(hit_msgs) == 2
    assert "ClickHouse-Cloud" in hit_msgs[1]["content"]

    # Unrelated absent query abstains completely
    svc2 = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "embed.sqlite3",
        embed_fn=fake_embed,
    )
    miss_msgs = await _push_context(
        svc2,
        [{"role": "user", "content": "What is our billing currency?"}],
    )
    assert len(miss_msgs) == 1


async def test_worker_mode_or_keyword_filtering_and_fallback_suppression():
    worker = _FakeOrWorker()
    await worker.start()
    try:
        # Worker returns unrelated recency chatter for an absent topic
        worker.search_response = {
            "observations": [
                {
                    "id": 99,
                    "type": "observation",
                    "title": "Standup",
                    "narrative": "Discussed lunch options and calendar invites.",
                    "project": "ws-atlas",
                }
            ]
        }
        svc = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
        )
        msgs = await _push_context(
            svc,
            [{"role": "user", "content": "What is our Atlas billing currency?"}],
        )
        # Unmatching recency fallback is dropped; nothing injected
        assert len(msgs) == 1
        assert len(worker.search_requests) == 1
        sent_query = worker.search_requests[0]["query"]
        assert " OR " in sent_query
        assert set(query_tokens("What is our Atlas billing currency?")) == set(
            sent_query.split(" OR ")
        )

        # Stopword-only query skips worker search entirely
        worker.search_requests.clear()
        svc_stop = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
        )
        stop_msgs = await _push_context(
            svc_stop,
            [{"role": "user", "content": "what is it"}],
        )
        assert len(stop_msgs) == 1
        assert worker.search_requests == []

        # Multi-revision chain returned by worker yields 2-step [prior, successor]
        worker.search_response = {
            "observations": [
                {
                    "id": 1,
                    "title": "Atlas queue",
                    "narrative": "Our Atlas queue is Copper.",
                    "project": "ws-atlas",
                },
                {
                    "id": 2,
                    "title": "Atlas queue",
                    "narrative": "Our Atlas queue is now Amber.",
                    "project": "ws-atlas",
                },
                {
                    "id": 3,
                    "title": "Atlas queue",
                    "narrative": "Our Atlas queue is now Green.",
                    "project": "ws-atlas",
                },
            ]
        }
        svc_chain = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
        )
        chain_msgs = await _push_context(
            svc_chain,
            [
                {
                    "role": "user",
                    "content": "What was our Atlas queue before switching to Green?",
                }
            ],
        )
        assert len(chain_msgs) == 2
        assert "Amber" in chain_msgs[1]["content"]
        assert "Green" in chain_msgs[1]["content"]
        assert "Copper" not in chain_msgs[1]["content"]
    finally:
        await worker.stop()


async def test_fts5_backfill_and_cross_project_isolation(tmp_path: Path):
    db_file = tmp_path / "legacy_pre_fts.sqlite3"
    con = sqlite3.connect(db_file)
    con.executescript(
        """
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project TEXT NOT NULL,
            user_id TEXT NOT NULL DEFAULT '',
            session_id TEXT NOT NULL DEFAULT '',
            kind TEXT NOT NULL DEFAULT 'observation',
            subject TEXT NOT NULL DEFAULT '',
            value TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL
        );
        INSERT INTO memories (project, user_id, session_id, kind, content, title, created_at)
        VALUES ('ws-orion', 'alice', '', 'observation',
                'Our Orion search engine is Typesense-27.', 'Orion search', 1.0);
        INSERT INTO memories (project, user_id, session_id, kind, content, title, created_at)
        VALUES ('ws-atlas', 'alice', '', 'observation',
                'Use PostgreSQL', 'Atlas db', 2.0);
        """
    )
    con.commit()
    con.close()

    svc_atlas = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    # Cross-project Orion query in Atlas must return nothing (zero leaks!)
    leak_msgs = await _push_context(
        svc_atlas,
        [{"role": "user", "content": "What is the Orion search engine?"}],
    )
    assert len(leak_msgs) == 1

    # Backfilled FTS5 finds Atlas free-form row
    svc_atlas_ok = ClaudeMemMemoryService(
        project="ws-atlas",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    ok_msgs = await _push_context(
        svc_atlas_ok,
        [{"role": "user", "content": "What database does Atlas use?"}],
    )
    assert len(ok_msgs) == 2
    assert "PostgreSQL" in ok_msgs[1]["content"]
    assert "Typesense-27" not in ok_msgs[1]["content"]


def test_filter_worker_or_observations_tie_breaking():
    obs = [
        {"id": 1, "title": "Old", "narrative": "Atlas cache uses Redis-7."},
        {"id": 2, "title": "Chatter", "narrative": "Lunch menu updated."},
        {"id": 3, "title": "New", "narrative": "Atlas cache switched to Valkey-8."},
    ]
    kept = filter_worker_or_observations(obs, "What is the Atlas cache tier?", limit=2)
    assert [item["id"] for item in kept] == [1, 3]


async def test_regression_worker_higher_id_nonchain_note_and_top_relevance():
    worker = _FakeOrWorker()
    await worker.start()
    try:
        worker.search_response = {
            "observations": [
                {"id": 1, "title": "db1", "narrative": "Our primary database is MySQL."},
                {"id": 2, "title": "db2", "narrative": "Our primary database is now Postgres."},
                {"id": 3, "title": "db3", "narrative": "Our primary database is now SQLite."},
                {"id": 4, "title": "db4", "narrative": "Our primary database is now DuckDB."},
                {"id": 5, "title": "db5", "narrative": "Our primary database is now CockroachDB."},
                {
                    "id": 6,
                    "title": "db pool",
                    "narrative": "Postgres primary database connection pool size is 20.",
                },
            ]
        }
        svc = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
            params=ClaudeMemMemoryService.InputParams(recall_limit=3),
        )
        cur_msgs = await _push_context(
            svc,
            [{"role": "user", "content": "What is our primary database?"}],
        )
        assert len(cur_msgs) == 2
        assert "CockroachDB" in cur_msgs[1]["content"]
        assert "connection pool" not in cur_msgs[1]["content"]

        svc_prev = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
        )
        prev_msgs = await _push_context(
            svc_prev,
            [
                {
                    "role": "user",
                    "content": "What was our primary database before switching to DuckDB?",
                }
            ],
        )
        assert len(prev_msgs) == 2
        assert "SQLite" in prev_msgs[1]["content"]
        assert "DuckDB" in prev_msgs[1]["content"]
        assert "CockroachDB" not in prev_msgs[1]["content"]

        # When no chain matches, top recall_limit by (-overlap, -id) are kept (not oldest!)
        worker.search_response = {
            "observations": [
                {"id": 1, "title": "a", "narrative": "Staging cache note."},
                {"id": 2, "title": "b", "narrative": "Oldest cache backup note."},
                {"id": 3, "title": "c", "narrative": "Cache latency telemetry alert."},
                {"id": 4, "title": "d", "narrative": "Cache failover region alert."},
            ]
        }
        svc_top = ClaudeMemMemoryService(
            project="ws-atlas",
            user_id="alice",
            mode="worker",
            worker_url=worker.base_url,
            params=ClaudeMemMemoryService.InputParams(recall_limit=2),
        )
        top_msgs = await _push_context(
            svc_top,
            [{"role": "user", "content": "Which cache alert fired?"}],
        )
        assert len(top_msgs) == 2
        assert "Cache latency telemetry alert." in top_msgs[1]["content"]
        assert "Cache failover region alert." in top_msgs[1]["content"]
        assert "Staging cache" not in top_msgs[1]["content"]
    finally:
        await worker.stop()


def test_regression_sixty_plus_notes_does_not_overstrip_domain_subject():
    records: list[dict[str, Any]] = [
        {"id": 1, "title": "db1", "text": "Our primary database is MySQL."},
        {"id": 2, "title": "db2", "text": "Our primary database is now Postgres."},
        {"id": 3, "title": "db3", "text": "Our primary database is now SQLite."},
        {"id": 4, "title": "db4", "text": "Our primary database is now DuckDB."},
        {"id": 5, "title": "db5", "text": "Our primary database is now CockroachDB."},
    ]
    for idx in range(6, 12):
        records.append(
            {
                "id": idx,
                "title": f"db ops {idx}",
                "text": f"Nightly primary database backup snapshot check {idx}.",
            }
        )
    for idx in range(12, 62):
        records.append(
            {
                "id": idx,
                "title": f"chatter {idx}",
                "text": f"General standup note {idx}: reviewed routine sprint backlog.",
            }
        )

    cur = hybrid_recall(records, "What datastore do we run?", project="ws-atlas")
    assert [r["id"] for r in cur] == [5]
    assert "CockroachDB" in cur[0]["text"]

    prev = hybrid_recall(
        records,
        "What was our primary database before switching to CockroachDB?",
        project="ws-atlas",
    )
    assert [r["id"] for r in prev] == [4, 5]
    assert "DuckDB" in prev[0]["text"]
    assert "CockroachDB" in prev[1]["text"]


def test_regression_anchor_word_boundary_no_substring_collision():
    records = [
        {"id": 1, "title": "lang1", "text": "Our backend language is Go."},
        {"id": 2, "title": "lang2", "text": "Our backend language is now Rust."},
        {"id": 3, "title": "lang3", "text": "Our backend language is now Mongo."},
    ]
    # "go" must NOT match inside "mongo"
    no_prior = hybrid_recall(
        records,
        "What backend language did we use before switching to Go?",
        project="ws-atlas",
    )
    assert no_prior == []

    mongo_prior = hybrid_recall(
        records,
        "What backend language did we use before switching to Mongo?",
        project="ws-atlas",
    )
    assert [r["id"] for r in mongo_prior] == [2, 3]
    assert "Rust" in mongo_prior[0]["text"]
    assert "Mongo" in mongo_prior[1]["text"]
