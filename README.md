# pipecat-claude-mem

Local-first, fail-open [Claude-Mem](https://github.com/thedotmack/claude-mem) memory service for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents.

`pipecat-claude-mem` is community-maintained under [`ajsai47/pipecat-claude-mem`](https://github.com/ajsai47/pipecat-claude-mem) for [Claude-Mem](https://github.com/thedotmack/claude-mem). It adds zero extra runtime dependencies beyond `pipecat-ai` itself, using Python's standard-library `sqlite3` for zero-daemon local persistence and Pipecat's bundled `aiohttp` and `pydantic` for optional Claude-Mem worker integration.

## Key Features

- **Zero-daemon local mode (`mode="local"`)**: Works out of the box with no API key and no external server. Stores revision-ordered technical decisions and explicit observations in local SQLite, scoped cleanly by `project`, `user_id`, and `session_id`.
- **Optional Claude-Mem worker mode (`mode="worker"`)**: Connects to an existing local Claude-Mem worker (`http://127.0.0.1:37777`) using an `aiohttp.ClientSession` managed in `setup()` and `cleanup()`.
- **Voice-safe latency budget**: Enforces a strict `recall_timeout_secs` (default `0.35s`) and **fails open** on timeout or backend errors so voice turns are never stalled.
- **Untrusted reference framing**: Injects a bounded memory block (`developer` role by default, configurable to `user`) at `position=1` **only when memories are non-empty**, explicitly labeled as untrusted historical data.
- **Opt-in turn capture**: Turn capture is **off by default** (`capture_turns=False`). When enabled, permitted turns are saved in tracked background tasks (`self.create_task`) cancelled cleanly in idempotent `cleanup()`.
- **Connection-time greetings**: Exposes `await memory.get_memories()` (parity with Pipecat's `Mem0MemoryService`).

## Installation

```bash
uv add pipecat-claude-mem
```

Or with `pip`:

```bash
pip install pipecat-claude-mem
```

Requires Python 3.11–3.14 and `pipecat-ai>=1.10.0`.

## 30-Second Proof It Works

Verify zero-daemon local persistence (`mode="local"`) with zero API keys:

```bash
python3 -c '
import asyncio, tempfile, os
from pipecat_claude_mem import ClaudeMemMemoryService

async def main():
    with tempfile.TemporaryDirectory() as d:
        mem = ClaudeMemMemoryService(project="demo", user_id="u1", mode="local", db_path=os.path.join(d, "mem.db"))
        await mem.add_memory("We switched to PostgreSQL 17.")
        print(await mem.get_memories())

asyncio.run(main())
'
```

## Usage

Insert `ClaudeMemMemoryService` after the user context aggregator and before the LLM service:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat_claude_mem import ClaudeMemMemoryService

# Local zero-daemon mode (default): no API key or background daemon needed
memory = ClaudeMemMemoryService(
    project="voice-assistant",
    user_id="caller-42",
    session_id="call-001",
    mode="local",
    params=ClaudeMemMemoryService.InputParams(
        recall_limit=3,
        recall_timeout_secs=0.35,
        capture_turns=False,  # Opt-in: set True to record permitted user turns
    ),
)

# Optional: connect to a local Claude-Mem worker instead
# memory = ClaudeMemMemoryService(
#     project="voice-assistant",
#     user_id="caller-42",
#     mode="worker",
#     worker_url="http://127.0.0.1:37777",
# )

context = LLMContext()
user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        memory,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

### Explicit Memory Writes & Connection Greetings

```python
# Store a decision or observation explicitly
await memory.add_memory("We switched to PostgreSQL for the primary database.")

# Fetch recent scoped memories on client connect
recent = await memory.get_memories()
```

## Running the Foundational Example

1. Install example extras (`deepgram`, `elevenlabs`, `openai`, `daily` or `webrtc`):

```bash
uv add "pipecat-ai[daily,deepgram,elevenlabs,openai]" pipecat-claude-mem
```

2. Export required API keys:

```bash
export DEEPGRAM_API_KEY=...
export OPENAI_API_KEY=...
export ELEVENLABS_API_KEY=...
export DAILY_API_KEY=...
```

3. Run the example bot (uses zero-daemon `mode="local"` by default, or set `CLAUDE_MEM_MODE=worker` and `CLAUDE_MEM_WORKER_URL=http://127.0.0.1:37777`):

```bash
uv run examples/rag-claude-mem.py
```

## Compatibility

Tested with **Pipecat v1.19.0** on Python 3.12 (compatible with `pipecat-ai>=1.10.0` and Python 3.11–3.14).

## License

BSD-2-Clause. See [LICENSE](https://github.com/ajsai47/pipecat-claude-mem/blob/main/LICENSE) for details.
