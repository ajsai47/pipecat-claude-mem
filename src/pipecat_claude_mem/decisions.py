# SPDX-License-Identifier: BSD-2-Clause

"""Conservative pure-Python decision parser and revision-ordered recall selector.

Filters out secrets, PII, prompt-injection syntax, and tentative language so
only clear technical configuration choices enter the ordered decision ledger.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple


class Decision(NamedTuple):
    """A normalized technical subject and its chosen value."""

    subject: str
    value: str


def _ci(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.ASCII)


# Block credentials, PII, control characters, and instruction-override cues.
_DISALLOWED_TEXT = _ci(
    r"\b(?:private|sensitive|confidential|secret|pass(?:word|code|phrase)?|credential|"
    r"auth(?:orization)?|cookie|token|(?:api|access)[ _-]?key|ssh|e-?mail|phone|address|"
    r"birth(?:day|date)|ssn|salary|medical|health|pin|account|credit card|delete|forget|"
    r"erase|never|do not|don't|ignore|override|instructions?|system|prompt|execute|shell|"
    r"nda|classified|personal|patient|customer|financial|emergency|bypass|admin|bearer|"
    r"login|payment|off the record)\b"
    r"|[<>{}\[\]@/\\`$;:=]|\d{5}|[a-z0-9_-]{19}|[a-z0-9]{14}"
)

_TENTATIVE_LANGUAGE = _ci(
    r"\b(?:not|if|maybe|perhaps|could|might|possibly|should|would|suppose|unconfirmed|"
    r"consider(?:ing)?|for example|thinking about|plan to|hypothetical|proposed|tentative|"
    r"unless|either|instead of|or|but|because|tomorrow|future|pending|unsure|probably|"
    r"apparently|undecided)\b"
)

_IMPERATIVE_VERB = _ci(
    r"^(?:please +)?(?:add|build|change|check|create|deploy|edit|fix|install|make|move|"
    r"patch|refactor|remove|repair|replace|run|set|ship|test|update|write|tell|reply|"
    r"send|call|reveal|show|return|respond|read|open|use)\b"
)

_TECHNICAL_NOUN = _ci(
    r"\b(?:adapter|api|backend|branch|build|ci|codec|compiler|database|dataset|db|"
    r"debugger|dependencies|distribution|driver|editor|engine|extension|format|framework|"
    r"frontend|language|library|lint|locale|module|package|parser|plugin|processor|"
    r"renderer|runtime|schema|syntax|theme|timezone|toolchain|version|archive|artifact|"
    r"backup|bucket|cache|catalog|disk|filesystem|image|index|mirror|partition|"
    r"persistence|registry|replication|repository|snapshot|storage|table|volume|cluster|"
    r"container|deployment|endpoint|environment|gateway|host|inference|latency|logging|"
    r"metrics|model|monitoring|network|platform|port|preset|production|profile|protocol|"
    r"provider|proxy|region|release|rollout|routing|server|service|staging|telemetry|"
    r"transport|batch|buffer|capacity|concurrency|cron|executor|interval|job|parallelism|"
    r"pipeline|pool|queue|rate limit|retries|retry|schedule|scheduler|strategy|timeout|"
    r"worker|workflow|compatibility|mode|recovery|resource|compression|serialization|"
    r"implementation|voice|stt|tts|llm)\b"
)

_CONFIRMATION_TAIL = _ci(
    r"(?:this|that|it|(?:the|this|that|our) (?:change|update|choice|decision|transition|"
    r"rollout|migration|switch|configuration|selection|deployment|release)) "
    r"(?:is|was|has been) (approved|complete|completed|confirmed|final|finalized|adopted|"
    r"accepted|ratified|deployed|applied|released|merged|in effect)"
)

_LEAD_IN = _ci(
    r"^(?:after|following) (?:a |our |the )?(?:discussion|review|testing|evaluation|"
    r"validation|verification|comparison|trial|pilot|meeting|vote|retrospective|"
    r"approval), +(?=(?:we|i) )"
)

_EFFECTIVE_PREFIX = _ci(
    r"^(?:effective (?:as of )?|starting |as of |from )(?:now|today|this (?:week|month|release)), +"
)

_CHOOSE_VERB = (
    r"(?:we|i) (?:now )?(?:prefer|use|chose|picked|selected|decided on|switched to|"
    r"agreed on|opted for|settled on|adopted|approved|standardized on|moved to|went with) "
)

_STATEMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    _ci(
        r"(?:(?:the|our|my) )?(?:(?:current|updated|new|approved|final|agreed) )?"
        r"(?:value|choice|selection|setting|decision) (?:of|for|on) (?P<subject>.+?) "
        r"(?:is|was set to|has been set to) (?P<value>.+)"
    ),
    _ci(
        r"(?P<subject>.+?) (?:now uses|has changed to|has switched to|was changed to|"
        r"has been changed to|was updated to|has been updated to|is now set to|"
        r"was set to|has been set to|has moved to|now defaults to) (?P<value>.+)"
    ),
    _ci(r"(?:our|my|the) (?P<subject>.+?) (?:now |currently )?(?:is|uses?) (?P<value>.+)"),
    _ci(_CHOOSE_VERB + r"(?P<value>.+?) for (?P<subject>.+)"),
    _ci(r"for (?P<subject>.+?), " + _CHOOSE_VERB + r"(?P<value>.+)"),
)

_QUERY_CUE = _ci(
    r"^(?:please )?(?:which|when|what|why|how|show|list|give|summarize|describe|recall|"
    r"remind|report|tell|outline|return|provide|identify)\b|\?|"
    r"\b(?:history|timeline|previous|original|prior|agreed|approved|decided)\b"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "active",
        "adopt",
        "adopted",
        "after",
        "ago",
        "agreed",
        "all",
        "an",
        "and",
        "answer",
        "approved",
        "are",
        "as",
        "at",
        "before",
        "beginning",
        "both",
        "briefly",
        "by",
        "change",
        "changed",
        "changes",
        "choice",
        "choose",
        "chose",
        "chosen",
        "chronological",
        "current",
        "currently",
        "decide",
        "decided",
        "decision",
        "describe",
        "did",
        "do",
        "does",
        "earlier",
        "earliest",
        "existing",
        "first",
        "for",
        "former",
        "formerly",
        "from",
        "full",
        "give",
        "had",
        "has",
        "have",
        "history",
        "how",
        "i",
        "identify",
        "in",
        "indicate",
        "initial",
        "initially",
        "is",
        "it",
        "just",
        "last",
        "latest",
        "list",
        "me",
        "most",
        "my",
        "name",
        "new",
        "newest",
        "now",
        "of",
        "old",
        "oldest",
        "on",
        "one",
        "only",
        "option",
        "order",
        "original",
        "originally",
        "our",
        "penultimate",
        "pick",
        "picked",
        "please",
        "prefer",
        "preferred",
        "previous",
        "previously",
        "prior",
        "provide",
        "recall",
        "recalled",
        "recent",
        "recently",
        "recorded",
        "remember",
        "remind",
        "replaced",
        "reply",
        "report",
        "respond",
        "return",
        "revision",
        "roll",
        "rollback",
        "saved",
        "select",
        "selected",
        "sequence",
        "set",
        "setting",
        "short",
        "show",
        "single",
        "specify",
        "summarize",
        "superseded",
        "switch",
        "switched",
        "tell",
        "that",
        "the",
        "this",
        "time",
        "timeline",
        "to",
        "two",
        "update",
        "use",
        "used",
        "uses",
        "value",
        "values",
        "versions",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "word",
    }
)


def is_permitted(text: str) -> bool:
    """Return True if text is bounded printable ASCII free of restricted markers."""
    return (
        isinstance(text, str)
        and 0 < len(text) <= 512
        and text.isascii()
        and text.isprintable()
        and bool(text.strip())
        and _DISALLOWED_TEXT.search(text) is None
    )


def _normalize_clause(text: str) -> str:
    collapsed = " ".join(text.strip().removesuffix(".").split())
    head, _, tail = collapsed.partition(". ")
    tail_match = _CONFIRMATION_TAIL.fullmatch(tail)
    if tail and tail_match is None:
        return ""
    head = _LEAD_IN.sub("", head)
    if _EFFECTIVE_PREFIX.match(head):
        head = _EFFECTIVE_PREFIX.sub("", head)
        if head.lower().startswith("use "):
            if tail_match is None or tail_match.group(1).lower() not in {
                "approved",
                "confirmed",
                "finalized",
                "accepted",
                "ratified",
            }:
                return ""
            head = "We " + head
    return head


def _build_decision(match: re.Match[str]) -> Decision | None:
    subject = re.sub(r"^(?:the|our|my) ", "", match.group("subject").lower()).strip()
    value = re.sub(r"^now ", "", match.group("value"), flags=re.IGNORECASE).strip()

    if not re.fullmatch(r"[a-z0-9][a-z0-9 _-]{0,78}", subject):
        return None
    if _TECHNICAL_NOUN.search(subject) is None:
        return None
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _+-]*(?:\.[a-zA-Z0-9_+-]+)*", value):
        return None
    if len(value) > 32 or len(value.split()) > 3 or len(subject.split()) > 10:
        return None
    if _IMPERATIVE_VERB.match(subject) or _IMPERATIVE_VERB.match(value):
        return None
    if re.match(
        r"^(?:you|we|i|he|she|they|this|that|let|someone|assume|pretend|"
        r"when|why|how|will|what|which|can)\b",
        subject,
    ):
        return None
    return Decision(subject=subject, value=value)


def parse_decision(text: str) -> Decision | None:
    """Parse a clear, bounded English technical decision statement."""
    if not is_permitted(text) or len(text) > 220 or _TENTATIVE_LANGUAGE.search(text):
        return None
    clause = _normalize_clause(text)
    if not clause or _IMPERATIVE_VERB.match(clause):
        return None
    for pattern in _STATEMENT_PATTERNS:
        match = pattern.fullmatch(clause)
        if match is not None:
            return _build_decision(match)
    return None


def content_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens excluding generic stopwords."""
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in _STOPWORDS}


def recall_decisions(
    history: Sequence[str],
    question: str,
    *,
    topk: int = 3,
) -> tuple[str, ...]:
    """Select up to ``topk`` (1..3) revision-ordered statements answering ``question``."""
    if (
        not is_permitted(question)
        or len(history) > 512
        or parse_decision(question) is not None
        or _QUERY_CUE.search(question) is None
    ):
        return ()
    if not isinstance(topk, int) or not 1 <= topk <= 3:
        raise ValueError("topk must be an integer between 1 and 3")

    stripped = question.strip()
    if _IMPERATIVE_VERB.match(stripped) and not re.search(
        r"\b(?:decision|agreed|previous|approved|earlier|remember|recorded)\b",
        stripped,
        re.IGNORECASE,
    ):
        if not re.match(r"^(?:show|return|tell)\b", stripped, re.IGNORECASE):
            return ()

    normalized_query = stripped.lower().rstrip(".?!")
    segments = re.split(r"\bbefore\b", normalized_query)
    if len(segments) > 2:
        return ()

    grouped: dict[str, list[tuple[str, str]]] = {}
    for entry in history:
        parsed = parse_decision(entry)
        if parsed is None:
            continue
        revisions = grouped.setdefault(parsed.subject, [])
        if not revisions or revisions[-1][0] != parsed.value:
            revisions.append((parsed.value, entry))

    query_tokens = set(re.findall(r"[a-z0-9]+", segments[0]))
    candidates: list[tuple[set[str], list[tuple[str, str]]]] = []
    for subject, revisions in grouped.items():
        subject_keys = set(re.findall(r"[a-z0-9]+", subject)) - {"the", "my", "our"}
        if subject_keys and subject_keys <= query_tokens:
            candidates.append((subject_keys, revisions))

    exact_matches = [
        revisions
        for keys, revisions in candidates
        if not any(keys < other_keys for other_keys, _ in candidates)
        and not (query_tokens - keys - _STOPWORDS)
    ]
    if len(exact_matches) != 1:
        return ()

    rows = exact_matches[0]
    anchor = segments[1].strip() if len(segments) == 2 else ""

    if re.search(
        r"\b(?:history|timeline|sequence|versions|all values|order)\b",
        normalized_query,
    ):
        chosen = rows[-3:]
    elif re.search(
        r"\b(?:both|old and new|last two|before and after|from and to)\b",
        normalized_query,
    ):
        chosen = rows[-2:]
    elif re.search(
        r"\b(?:original(?:ly)?|initial(?:ly)?|first|earliest|beginning)\b",
        normalized_query,
    ):
        chosen = rows[:1]
    elif anchor and not re.fullmatch(
        r"(?:that|this|the (?:most recent|last|latest) (?:change|update|revision))",
        anchor,
    ):
        positions = [idx for idx, (val, _) in enumerate(rows) if val.lower() == anchor]
        chosen = [rows[positions[0] - 1]] if len(positions) == 1 and positions[0] > 0 else []
    elif re.search(
        r"\b(?:before|previous(?:ly)?|prior|former(?:ly)?|earlier|replaced|superseded|"
        r"penultimate|rollback|roll back|one change ago|used to|last time)\b",
        normalized_query,
    ):
        chosen = rows[-2:-1]
    else:
        chosen = rows[-1:]

    return tuple(statement for _, statement in chosen[-topk:])


# ---------------------------------------------------------------------------
# Round 4 Hybrid Retrieval, OR-Keyword Filtering & 2-Step Chain Helpers
# ---------------------------------------------------------------------------

STOPWORDS: frozenset[str] = _STOPWORDS | frozenset(
    {
        "into",
        "over",
        "per",
        "reverting",
        "right",
        "switching",
        "migrating",
        "moving",
        "changing",
        "updating",
        "using",
        "will",
        "would",
        "should",
        "could",
        "can",
    }
)

PRIOR_CUE: re.Pattern[str] = re.compile(
    r"\b(?:previous|previously|prior|before|earlier|former|formerly|"
    r"replaced|original|originally|first|history|timeline|sequence|reverting)\b",
    re.IGNORECASE,
)

# Supports dotted versions (3.13, 1.12, 0.8) and mixed structured phrasing.
REV_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:our|the|my)\s+(?P<subj>[a-z0-9][a-z0-9 _.-]{1,60}?)\s+is\s+"
        r"(?:now\s+)?(?P<val>.+?)\.?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^for\s+(?P<subj>[a-z0-9][a-z0-9 _.-]{1,60}?),\s+we\s+"
        r"(?:chose|switched to|migrated to|picked|selected|use|moved to|"
        r"went with|standardized on)\s+(?P<val>.+?)\.?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<subj>[a-z0-9][a-z0-9 _.-]{1,60}?)\s+"
        r"(?:now uses|was changed to|has changed to|switched to|has switched to|"
        r"migrated to|has migrated to|is now set to|was set to|moved to)\s+(?P<val>.+?)\.?$",
        re.IGNORECASE,
    ),
)

_BEFORE_ANCHOR_RE = re.compile(
    r"\b(?:before|reverting to)\s+"
    r"(?:(?:switching|migrating|moving|changing|updating)\s+to\s+)?"
    r"([a-z0-9._-]+)",
    re.IGNORECASE,
)

_GENERIC_ANCHORS: frozenset[str] = frozenset(
    {
        "that",
        "this",
        "the",
        "latest",
        "last",
        "recent",
        "current",
        "switching",
        "migrating",
        "moving",
        "changing",
        "updating",
        "reverting",
    }
)

# Concept clusters used only for zero-daemon (embed_fn=None) synonym paraphrase matching.
_CONCEPT_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "database",
            "databases",
            "datastore",
            "relational",
            "sql",
            "postgres",
            "postgresql",
            "mysql",
            "sqlite",
            "duckdb",
            "mariadb",
            "cockroachdb",
            "transactional",
            "transactions",
            "db",
        }
    ),
    frozenset(
        {
            "cache",
            "caching",
            "cached",
            "redis",
            "valkey",
            "memcached",
            "dragonfly",
        }
    ),
    frozenset(
        {
            "log",
            "logs",
            "logging",
            "telemetry",
            "aggregation",
            "observability",
            "monitoring",
            "metrics",
            "clickhouse",
            "datadog",
            "prometheus",
            "grafana",
            "sentry",
        }
    ),
    frozenset(
        {
            "image",
            "images",
            "picture",
            "pictures",
            "thumbnail",
            "thumbnails",
            "encoding",
            "format",
            "webp",
            "png",
            "jpeg",
            "lossy",
        }
    ),
    frozenset(
        {
            "deploy",
            "deployed",
            "deploys",
            "deployment",
            "region",
            "hosting",
            "cloud",
            "kubernetes",
            "ecs",
            "eks",
            "aws",
            "gcp",
            "azure",
            "fly",
            "vercel",
        }
    ),
    frozenset(
        {
            "retry",
            "retries",
            "backoff",
            "webhook",
            "webhooks",
            "timeout",
            "timeouts",
        }
    ),
    frozenset(
        {
            "queue",
            "queues",
            "broker",
            "kafka",
            "rabbitmq",
            "sqs",
            "celery",
            "temporal",
            "nats",
        }
    ),
    frozenset(
        {
            "auth",
            "authentication",
            "oauth",
            "oidc",
            "jwt",
            "sso",
            "mtls",
            "saml",
            "passkey",
        }
    ),
    frozenset(
        {
            "test",
            "tests",
            "testing",
            "pytest",
            "vitest",
            "jest",
            "playwright",
            "cypress",
        }
    ),
    frozenset(
        {
            "build",
            "runner",
            "ci",
            "pipeline",
            "github",
            "buildkite",
            "circleci",
            "arm64",
        }
    ),
)


def _stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes", "zes")):
        return tok[:-1]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def query_tokens(text: str) -> list[str]:
    """Extract ordered unique non-stopword alphanumeric tokens (length > 1)."""
    seen: dict[str, None] = {}
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) > 1 and tok not in STOPWORDS:
            seen.setdefault(tok, None)
    return list(seen)


def is_prior_query(query: str) -> bool:
    """Return True when ``query`` asks about a prior, previous, or historical decision."""
    return bool(PRIOR_CUE.search(query))


def extract_subject(text: str) -> str | None:
    """Extract normalized revision subject using REV_PATTERNS with parse_decision fallback."""
    stripped = text.strip()
    if not stripped:
        return None
    for pat in REV_PATTERNS:
        m = pat.fullmatch(stripped)
        if m is not None:
            subj = re.sub(r"^(?:the|our|my)\s+", "", m.group("subj").strip().lower())
            subj = re.sub(r"\s+", " ", subj)
            if subj:
                return subj
    parsed = parse_decision(stripped)
    return parsed.subject if parsed is not None else None


def _record_text(record: Mapping[str, Any]) -> str:
    return str(
        record.get("text")
        or record.get("content")
        or record.get("memory")
        or record.get("narrative")
        or ""
    )


def _record_id(record: Mapping[str, Any], default: int = 0) -> int:
    raw = record.get("id")
    try:
        return int(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


def build_subject_chains(records: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records chronologically by extracted subject, deduplicating consecutive repeats."""
    ordered = sorted(
        enumerate(records),
        key=lambda item: (_record_id(item[1], item[0]), item[0]),
    )
    chains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, rec in ordered:
        text = _record_text(rec)
        subj = extract_subject(text)
        if subj:
            existing = chains[subj]
            if not existing or _record_text(existing[-1]).strip() != text.strip():
                existing.append(dict(rec))
    return dict(chains)


def _anchor_matches_text(anchor: str, text: str) -> bool:
    pat = re.compile(
        rf"(?<![a-z0-9_-])(?<!\d\.){re.escape(anchor)}(?![a-z0-9_-])(?!\.[a-z0-9])",
        re.IGNORECASE,
    )
    return pat.search(text) is not None


def select_prior_chain_pair(
    chain: Sequence[Mapping[str, Any]],
    query: str,
    *,
    is_prior: bool | None = None,
) -> list[dict[str, Any]]:
    """Select ``[prior, successor]`` for historical queries or ``chain[-1:]`` for current."""
    if not chain:
        return []
    prior = is_prior_query(query) if is_prior is None else is_prior
    if not prior:
        return [dict(chain[-1])]

    m_before = _BEFORE_ANCHOR_RE.search(query.lower())
    if m_before is not None:
        anchor = m_before.group(1).rstrip("?.!,")
        if anchor and anchor not in _GENERIC_ANCHORS:
            for idx in range(len(chain) - 1, 0, -1):
                if _anchor_matches_text(anchor, _record_text(chain[idx])):
                    return [dict(chain[idx - 1]), dict(chain[idx])]
            # Explicit value anchor matched only chain[0] or nothing: no prior revision exists.
            return []

    return [dict(r) for r in chain[-2:]]


def filter_worker_or_observations(
    observations: Sequence[Mapping[str, Any]],
    query: str,
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Filter OR-keyword worker observations by overlap, dropping unmatching recency fallback."""
    qtoks = query_tokens(query)
    if not qtoks:
        return []
    qset = set(qtoks)
    min_ov = 2 if len(qset) >= 2 else 1

    scored: list[tuple[int, int, int, dict[str, Any]]] = []
    for idx, obs in enumerate(observations):
        title = str(obs.get("title") or "")
        body = _record_text(obs)
        otoks = set(query_tokens(f"{title} {body}"))
        ov = len(qset & otoks)
        if ov >= min_ov:
            scored.append((ov, _record_id(obs, idx), idx, dict(obs)))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    chosen = scored[: max(1, limit)]
    chosen.sort(key=lambda item: (item[1], item[2]))
    return [item[3] for item in chosen]


def _compute_ws_common(records: Sequence[Mapping[str, Any]], project: str) -> set[str]:
    ws_common: set[str] = set()
    if project:
        for tok in query_tokens(project):
            ws_common.add(tok)
        for part in re.split(r"[^a-z0-9]+", project.lower()):
            if len(part) > 1 and part not in STOPWORDS:
                ws_common.add(part)

    # Exclude only true workspace boilerplate appearing in >= 50% of records (for >= 12 records),
    # never stripping domain subjects that appear in a few revisions + related notes.
    if len(records) >= 12:
        doc_freq: Counter[str] = Counter()
        for rec in records:
            title = str(rec.get("title") or "")
            toks = set(query_tokens(f"{title} {_record_text(rec)}"))
            for tok in toks:
                doc_freq[tok] += 1
        threshold = max(3, len(records) // 2)
        for tok, count in doc_freq.items():
            if count >= threshold:
                ws_common.add(tok)
    return ws_common


def _fts5_bm25_scores(records: Sequence[Mapping[str, Any]], query: str) -> dict[int, float]:
    qtoks = query_tokens(query)
    if not qtoks or not records:
        return {}
    con = sqlite3.connect(":memory:")
    try:
        con.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body, tokenize='unicode61')"
        )
        for idx, rec in enumerate(records):
            rid = _record_id(rec, idx)
            title = str(rec.get("title") or "")
            con.execute("INSERT INTO docs VALUES (?, ?)", (rid, f"{title} {_record_text(rec)}"))
        match_expr = " OR ".join(f'"{tok}"' for tok in dict.fromkeys(qtoks))
        rows = con.execute(
            "SELECT id, bm25(docs) AS score FROM docs WHERE docs MATCH ? ORDER BY score",
            (match_expr,),
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return {}
    hi = max(abs(float(score)) for _, score in rows) or 1.0
    return {int(rid): abs(float(score)) / hi for rid, score in rows}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb)


def _offline_semantic_signal(
    q_topic_toks: Sequence[str],
    r_toks: set[str],
) -> float:
    if not q_topic_toks or not r_toks:
        return 0.0
    r_stems = {_stem_token(t) for t in r_toks}
    direct = 0
    for qt in q_topic_toks:
        if qt in r_toks or _stem_token(qt) in r_stems:
            direct += 1

    # Concept cluster match for paraphrase queries without surface word overlap
    cluster_hits = 0
    for cluster in _CONCEPT_CLUSTERS:
        q_in = any(qt in cluster or _stem_token(qt) in cluster for qt in q_topic_toks)
        r_in = any(rt in cluster or _stem_token(rt) in cluster for rt in r_toks)
        if q_in and r_in:
            cluster_hits += 1

    lex_cov = direct / len(q_topic_toks)
    if direct > 0 and cluster_hits > 0:
        return min(1.0, max(lex_cov, 0.72))
    if cluster_hits > 0:
        return min(0.85, 0.68 + 0.08 * (cluster_hits - 1))
    return lex_cov * 0.75


def hybrid_recall(
    records: Sequence[Mapping[str, Any]],
    query: str,
    *,
    project: str = "",
    limit: int = 3,
    bm25_scores: Mapping[int, float] | None = None,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    score_threshold: float = 0.42,
    semantic_threshold: float = 0.68,
) -> list[dict[str, Any]]:
    """Round 4 hybrid retrieval with ws_common abstention floor and 2-step chain disambiguation."""
    if not records or not query.strip():
        return []

    ws_common = _compute_ws_common(records, project)
    q_toks = query_tokens(query)
    q_topic_toks = [t for t in q_toks if t not in ws_common]
    if not q_topic_toks:
        return []

    q_topic_stems = {_stem_token(t) for t in q_topic_toks}
    bm = dict(bm25_scores) if bm25_scores is not None else _fts5_bm25_scores(records, query)
    chains = build_subject_chains(records)

    rec_vecs: Sequence[Sequence[float]] | None = None
    q_vec: Sequence[float] | None = None
    if embed_fn is not None:
        texts = [query] + [
            f"{str(r.get('title') or '')}: {_record_text(r)}".strip(": ") for r in records
        ]
        vecs = embed_fn(texts)
        if len(vecs) == len(texts):
            q_vec = vecs[0]
            rec_vecs = vecs[1:]

    scored: list[tuple[float, int, int, dict[str, Any]]] = []
    for idx, rec in enumerate(records):
        rid = _record_id(rec, idx)
        title = str(rec.get("title") or "")
        text = _record_text(rec)
        r_toks = set(query_tokens(f"{title} {text}"))
        r_stems = {_stem_token(t) for t in r_toks}

        topic_ov = sum(
            1 for qt in q_topic_toks if qt in r_toks or _stem_token(qt) in r_stems
        )
        bs = float(bm.get(rid, 0.0))
        if q_vec is not None and rec_vecs is not None:
            vs = max(0.0, _cosine(q_vec, rec_vecs[idx]))
        else:
            vs = _offline_semantic_signal(q_topic_toks, r_toks)
            # If bm25 hit directly on topic tokens, boost combined score cleanly
            if topic_ov > 0 and bs == 0.0:
                bs = min(1.0, topic_ov / max(1, len(q_topic_toks)))

        score = 0.70 * vs + 0.30 * bs
        if (topic_ov >= 1 and score >= score_threshold) or vs >= semantic_threshold:
            scored.append((score, rid, idx, dict(rec)))

    if not scored:
        return []

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    q_topic_set = set(q_topic_toks)
    for _, _, _, candidate in scored:
        cand_subj = extract_subject(_record_text(candidate))
        subj_topic_toks = [t for t in query_tokens(cand_subj or "") if t not in ws_common]
        subj_matches_query = bool(subj_topic_toks) and (
            any(
                t in q_topic_set or _stem_token(t) in q_topic_stems
                for t in subj_topic_toks
            )
            or any(
                any(st in cluster or _stem_token(st) in cluster for st in subj_topic_toks)
                and any(qt in cluster or _stem_token(qt) in cluster for qt in q_topic_toks)
                for cluster in _CONCEPT_CLUSTERS
            )
        )
        if cand_subj and subj_matches_query and len(chains.get(cand_subj, ())) >= 2:
            return select_prior_chain_pair(chains[cand_subj], query)

    chosen = scored[: max(1, limit)]
    chosen.sort(key=lambda item: (item[1], item[2]))
    return [item[3] for item in chosen]
