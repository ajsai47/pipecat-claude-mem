# Changelog

All notable changes to `pipecat-claude-mem` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- Initial release of `ClaudeMemMemoryService`, a local-first Pipecat `FrameProcessor`.
- `mode="local"` zero-daemon SQLite backend scoped by `project`, `user_id`, and `session_id` with revision-ordered decision recall and explicit observation lookup.
- `mode="worker"` optional HTTP client for a local Claude-Mem worker (`http://127.0.0.1:37777`) built on Pipecat's bundled `aiohttp`.
- Strict per-turn `recall_timeout_secs` (default `0.35s`) that fails open without blocking voice turns.
- Bounded, untrusted reference context injection (`developer` or `user` role) inserted only when recall returns non-empty memories.
- Opt-in background turn capture (`capture_turns=False` by default) with idempotent task and connection teardown in `cleanup()`.
- `get_memories()` helper for connection-time greetings and `add_memory()` for explicit writes.
- Foundational Pipecat v1.19.0 voice agent example (`examples/rag-claude-mem.py`).

### Compatibility
- Tested with Pipecat v1.19.0 on Python 3.12 (supports Python 3.11–3.14 and `pipecat-ai>=1.10.0`).
