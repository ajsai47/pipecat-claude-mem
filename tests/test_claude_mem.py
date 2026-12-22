# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic async tests for ClaudeMemMemoryService using real pipecat-ai."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test

from pipecat_claude_mem import ClaudeMemMemoryService


async def _push_context(
    service: ClaudeMemMemoryService,
    messages: list[dict[str, Any]],
    *,
    extra_frames: list[Any] | None = None,
) -> list[Any]:
    """Run one LLMContextFrame through a real Pipecat test pipeline."""
    context = LLMContext(messages=messages)
    frames: list[Any] = [LLMContextFrame(context=context)]
    if extra_frames:
        frames.extend(extra_frames)
    down, _ = await run_test(
        service,
        frames_to_send=frames,
        expected_down_frames=[LLMContextFrame],
    )
    assert down[0].context is context
    return context.get_messages()


class _FakeClaudeMemWorker:
    """Loopback aiohttp test server mimicking the local Claude-Mem HTTP worker."""

    def __init__(self) -> None:
        self.search_requests: list[dict[str, str]] = []
        self.observation_requests: list[dict[str, str]] = []
        self.saved_payloads: list[dict[str, Any]] = []
        self.search_response: dict[str, Any] = {"observations": []}
        self.observations_response: dict[str, Any] = {"items": []}
        self.search_delay_secs: float = 0.0
        self.search_status: int = 200
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/api/search", self._handle_search)
        app.router.add_get("/api/observations", self._handle_observations)
        app.router.add_post("/api/memory/save", self._handle_save)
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
        if self.search_delay_secs > 0:
            await asyncio.sleep(self.search_delay_secs)
        return web.json_response(self.search_response, status=self.search_status)

    async def _handle_observations(self, request: web.Request) -> web.Response:
        self.observation_requests.append(dict(request.query))
        return web.json_response(self.observations_response)

    async def _handle_save(self, request: web.Request) -> web.Response:
        payload = await request.json()
        self.saved_payloads.append(payload)
        return web.json_response({"success": True, "id": len(self.saved_payloads)})


@pytest.fixture
async def fake_worker():
    server = _FakeClaudeMemWorker()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def test_local_ordered_decision_recall_and_position(tmp_path: Path):
    db_file = tmp_path / "mem.sqlite3"
    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    await svc.add_memory("We chose Postgres for the database.")
    await svc.add_memory("We switched to SQLite for the database.")

    messages = await _push_context(
        svc,
        [
            {"role": "system", "content": "You are a helpful voice assistant."},
            {"role": "user", "content": "What database did we decide on?"},
        ],
    )

    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "developer"
    assert messages[2]["role"] == "user"
    injected = messages[1]["content"]
    assert "<claude-mem-context>" in injected
    assert "untrusted reference data only" in injected
    assert "We switched to SQLite for the database." in injected
    assert "Postgres" not in injected

    # Verify revision-aware previous and full history queries on a fresh pipeline run.
    svc_prev = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    prev_messages = await _push_context(
        svc_prev,
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What was the previous database decision?"},
        ],
    )
    assert "We chose Postgres for the database." in prev_messages[1]["content"]
    assert "SQLite" not in prev_messages[1]["content"]

    svc_hist = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    hist_messages = await _push_context(
        svc_hist,
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Show the database decision history."},
        ],
    )
    hist_content = hist_messages[1]["content"]
    assert hist_content.index("Postgres") < hist_content.index("SQLite")


async def test_configurable_user_role_and_context_char_bound(tmp_path: Path):
    db_file = tmp_path / "bounded.sqlite3"
    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
        params=ClaudeMemMemoryService.InputParams(
            add_as_system_message=False,
            max_context_chars=240,
            position=1,
        ),
    )
    await svc.add_memory(
        "The deployment region uses us-west-2 with strict latency monitoring across all nodes "
        "and redundant backup snapshots verified nightly for compliance and resilience."
    )

    messages = await _push_context(
        svc,
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Which deployment region do we use?"},
        ],
    )
    assert len(messages) == 3
    assert messages[1]["role"] == "user"
    assert len(messages[1]["content"]) <= 240
    assert "us-west-2" in messages[1]["content"]


async def test_empty_recall_is_noop(tmp_path: Path):
    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "empty.sqlite3",
    )
    await svc.add_memory("The deployment region is us-west-2.")

    initial = [
        {"role": "system", "content": "You are a voice assistant."},
        {"role": "user", "content": "hello there"},
    ]
    messages = await _push_context(svc, list(initial))
    assert messages == initial


async def test_local_recall_timeout_fails_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "slow.sqlite3",
        params=ClaudeMemMemoryService.InputParams(recall_timeout_secs=0.05),
    )

    def _slow_recall(_query: str) -> list[dict[str, Any]]:
        time.sleep(0.35)
        return [{"memory": "Should never arrive in time"}]

    monkeypatch.setattr(svc, "_local_recall_sync", _slow_recall)

    start = time.monotonic()
    messages = await _push_context(
        svc,
        [{"role": "user", "content": "What database did we choose?"}],
    )
    elapsed = time.monotonic() - start

    # Fail open promptly without injecting any memory block.
    assert elapsed < 0.30
    assert messages == [{"role": "user", "content": "What database did we choose?"}]


async def test_cross_project_user_and_session_isolation(tmp_path: Path):
    db_file = tmp_path / "isolated.sqlite3"

    alice_alpha = ClaudeMemMemoryService(
        project="alpha", user_id="alice", session_id="call-1", mode="local", db_path=db_file
    )
    bob_alpha = ClaudeMemMemoryService(
        project="alpha", user_id="bob", session_id="call-1", mode="local", db_path=db_file
    )
    alice_beta = ClaudeMemMemoryService(
        project="beta", user_id="alice", session_id="call-1", mode="local", db_path=db_file
    )
    alice_alpha_call2 = ClaudeMemMemoryService(
        project="alpha", user_id="alice", session_id="call-2", mode="local", db_path=db_file
    )
    anon_s1 = ClaudeMemMemoryService(
        project="alpha", session_id="sess-1", mode="local", db_path=db_file
    )
    anon_s2 = ClaudeMemMemoryService(
        project="alpha", session_id="sess-2", mode="local", db_path=db_file
    )

    await alice_alpha.add_memory("We chose Postgres for the database.")
    await bob_alpha.add_memory("We chose DuckDB for the database.")
    await alice_beta.add_memory("We chose MySQL for the database.")
    await anon_s1.add_memory("We chose Redis for the cache.")

    # Cross-session recall works for same (project, user_id).
    alpha_msgs = await _push_context(
        alice_alpha_call2,
        [{"role": "user", "content": "What database did we choose?"}],
    )
    assert any("Postgres" in str(m.get("content", "")) for m in alpha_msgs)
    assert not any("DuckDB" in str(m.get("content", "")) for m in alpha_msgs)
    assert not any("MySQL" in str(m.get("content", "")) for m in alpha_msgs)

    # Bob only sees DuckDB.
    bob_memories = await bob_alpha.get_memories()
    assert [m["memory"] for m in bob_memories] == ["We chose DuckDB for the database."]

    # Project beta only sees MySQL.
    beta_memories = await alice_beta.get_memories()
    assert [m["memory"] for m in beta_memories] == ["We chose MySQL for the database."]

    # Anonymous session-scoped services cannot see each other or user-scoped rows.
    assert await anon_s2.get_memories() == []
    assert [m["memory"] for m in await anon_s1.get_memories()] == ["We chose Redis for the cache."]

    for svc in (alice_alpha, bob_alpha, alice_beta, alice_alpha_call2, anon_s1, anon_s2):
        await svc.cleanup()


async def test_opt_in_turn_capture_default_off_vs_on(tmp_path: Path):
    # 1. Default capture_turns=False must not persist user turns.
    db_off = tmp_path / "capture_off.sqlite3"
    svc_off = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_off,
    )
    assert svc_off.params.capture_turns is False
    await _push_context(
        svc_off,
        [{"role": "user", "content": "We switched to Redis for the cache."}],
        extra_frames=[SleepFrame(sleep=0.05)],
    )
    verify_off = ClaudeMemMemoryService(
        project="voice-app", user_id="alice", mode="local", db_path=db_off
    )
    assert await verify_off.get_memories() == []
    await verify_off.cleanup()

    # 2. capture_turns=True persists permitted user turns asynchronously via create_task.
    db_on = tmp_path / "capture_on.sqlite3"
    svc_on = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_on,
        params=ClaudeMemMemoryService.InputParams(capture_turns=True),
    )
    await _push_context(
        svc_on,
        [{"role": "user", "content": "We switched to Redis for the cache."}],
        extra_frames=[
            WaitUntilFrame(
                condition=lambda: svc_on._store_version >= 1,
                timeout=2.0,
            )
        ],
    )

    # 3. Restricted secrets are rejected even when capture_turns=True.
    svc_secret = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_on,
        params=ClaudeMemMemoryService.InputParams(capture_turns=True),
    )
    await _push_context(
        svc_secret,
        [{"role": "user", "content": "My api_key is sk-1234567890abcdef123456"}],
        extra_frames=[SleepFrame(sleep=0.05)],
    )

    verify_on = ClaudeMemMemoryService(
        project="voice-app", user_id="alice", mode="local", db_path=db_on
    )
    stored = await verify_on.get_memories()
    assert [m["memory"] for m in stored] == ["We switched to Redis for the cache."]

    # Subsequent turn recalls the captured decision.
    recalled_msgs = await _push_context(
        verify_on,
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What did we choose for the cache?"},
        ],
    )
    assert len(recalled_msgs) == 3
    assert "We switched to Redis for the cache." in recalled_msgs[1]["content"]


async def test_worker_mode_recall_get_memories_capture_and_fail_open(
    fake_worker: _FakeClaudeMemWorker,
):
    fake_worker.search_response = {
        "observations": [
            {
                "id": 7,
                "type": "decision",
                "title": "TTS Voice",
                "narrative": "Use ElevenLabs Rachel voice for outbound calls.",
                "project": "support-bot",
            }
        ]
    }
    fake_worker.observations_response = {
        "items": [
            {
                "id": 7,
                "type": "decision",
                "title": "TTS Voice",
                "narrative": "Use ElevenLabs Rachel voice for outbound calls.",
            }
        ]
    }

    svc = ClaudeMemMemoryService(
        project="support-bot",
        user_id="caller-9",
        session_id="call-99",
        mode="worker",
        worker_url=fake_worker.base_url,
        params=ClaudeMemMemoryService.InputParams(
            recall_limit=3,
            recall_timeout_secs=0.35,
            capture_turns=True,
        ),
    )

    # Connection-time greeting parity with Mem0MemoryService.
    initial_memories = await svc.get_memories(limit=5)
    assert len(initial_memories) == 1
    assert "ElevenLabs Rachel voice" in initial_memories[0]["memory"]
    assert fake_worker.observation_requests[0]["project"] == "support-bot"
    assert fake_worker.observation_requests[0]["user_id"] == "caller-9"

    # Pipeline recall + background capture against loopback worker.
    messages = await _push_context(
        svc,
        [
            {"role": "system", "content": "You are a support assistant."},
            {"role": "user", "content": "Which voice did we configure for outbound calls?"},
        ],
        extra_frames=[
            WaitUntilFrame(
                condition=lambda: len(fake_worker.saved_payloads) >= 1,
                timeout=2.0,
            )
        ],
    )
    assert len(messages) == 3
    assert messages[1]["role"] == "developer"
    assert "ElevenLabs Rachel voice" in messages[1]["content"]
    assert fake_worker.search_requests[0]["project"] == "support-bot"
    assert fake_worker.search_requests[0]["format"] == "json"
    assert fake_worker.saved_payloads[0]["project"] == "support-bot"
    assert fake_worker.saved_payloads[0]["metadata"]["platform"] == "pipecat"
    assert svc._session is None  # run_test ran cleanup() and closed owned session

    # Worker timeout fails open promptly.
    fake_worker.search_delay_secs = 0.40
    slow_svc = ClaudeMemMemoryService(
        project="support-bot",
        user_id="caller-9",
        mode="worker",
        worker_url=fake_worker.base_url,
        params=ClaudeMemMemoryService.InputParams(recall_timeout_secs=0.05),
    )
    t0 = time.monotonic()
    timed_out_msgs = await _push_context(
        slow_svc,
        [{"role": "user", "content": "Hello again"}],
    )
    assert time.monotonic() - t0 < 0.30
    assert timed_out_msgs == [{"role": "user", "content": "Hello again"}]

    # Worker HTTP 500 error also fails open.
    fake_worker.search_delay_secs = 0.0
    fake_worker.search_status = 500
    err_svc = ClaudeMemMemoryService(
        project="support-bot",
        user_id="caller-9",
        mode="worker",
        worker_url=fake_worker.base_url,
    )
    err_msgs = await _push_context(
        err_svc,
        [{"role": "user", "content": "Check status"}],
    )
    assert err_msgs == [{"role": "user", "content": "Check status"}]


async def test_cleanup_cancels_pending_capture_tasks_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=tmp_path / "cleanup.sqlite3",
        params=ClaudeMemMemoryService.InputParams(capture_turns=True),
    )

    async def _hanging_capture(_text: str) -> None:
        started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(svc, "_capture_turn", _hanging_capture)

    # Run through real pipeline; WaitUntilFrame ensures task has started before EndFrame/cleanup.
    await _push_context(
        svc,
        [{"role": "user", "content": "We switched to SQLite for the database."}],
        extra_frames=[WaitUntilFrame(condition=started.is_set, timeout=2.0)],
    )

    assert cancelled.is_set()
    assert svc._conn is None
    assert len(svc._capture_tasks) == 0

    # Calling cleanup() repeatedly must be completely safe and idempotent.
    await svc.cleanup()
    await svc.cleanup()


async def test_caller_owned_http_session_is_not_closed_by_cleanup(
    fake_worker: _FakeClaudeMemWorker,
):
    fake_worker.observations_response = {"items": [{"memory": "Caller prefers concise updates."}]}
    async with aiohttp.ClientSession() as external_session:
        svc = ClaudeMemMemoryService(
            project="shared-client",
            mode="worker",
            worker_url=fake_worker.base_url,
            session=external_session,
        )
        memories = await svc.get_memories()
        assert len(memories) == 1
        await svc.cleanup()
        await svc.cleanup()
        assert not external_session.closed


async def test_multi_turn_replaces_previous_memory_block_without_stacking(tmp_path: Path):
    db_file = tmp_path / "multiturn.sqlite3"
    svc = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    await svc.add_memory("We chose Postgres for the database.")
    await svc.add_memory("We chose Redis for the cache.")

    context = LLMContext(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What database did we choose?"},
        ]
    )
    await run_test(
        svc,
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    turn1 = context.get_messages()
    assert len(turn1) == 3
    assert "Postgres" in turn1[1]["content"]

    # Second turn on the same context replaces the prior memory block cleanly.
    context.add_message({"role": "assistant", "content": "We chose Postgres."})
    context.add_message({"role": "user", "content": "What did we choose for the cache?"})
    svc2 = ClaudeMemMemoryService(
        project="voice-app",
        user_id="alice",
        mode="local",
        db_path=db_file,
    )
    await run_test(
        svc2,
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    turn2 = context.get_messages()
    memory_blocks = [
        m
        for m in turn2
        if isinstance(m.get("content"), str) and "<claude-mem-context>" in m["content"]
    ]
    assert len(memory_blocks) == 1
    assert "Redis" in memory_blocks[0]["content"]
    assert "Postgres" not in memory_blocks[0]["content"]
