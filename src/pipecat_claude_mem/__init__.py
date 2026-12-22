# SPDX-License-Identifier: BSD-2-Clause

"""Local-first Claude-Mem memory integration for Pipecat."""

from pipecat_claude_mem.decisions import Decision
from pipecat_claude_mem.memory import ClaudeMemMemoryService

__all__ = [
    "ClaudeMemMemoryService",
    "Decision",
    "__version__",
]

__version__ = "0.1.0"
