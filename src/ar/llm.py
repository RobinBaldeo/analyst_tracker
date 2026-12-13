"""Claude Haiku calls for headlines the regex can't read, and for firm-name grouping.

Every result is cached in data/interim/llm_cache.jsonl, keyed by a hash of
(prompt version, model, input), so the same title is never sent twice and a
rerun makes no LLM calls. If no Claude credentials are available the client
marks itself unavailable and callers leave those rows to regex results only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import LLM_CACHE_FILE

PROMPT_VERSION = "2026-12-07.2"   # .2: commentary split into single_firm_commentary / roundup

T_ACTIONS = ["raised", "lowered", "initiated", "upgraded", "downgraded", "reiterated", "maintained", "other"]
T_TYPES = ["official_12m", "long_term", "scenario", "single_firm_commentary", "roundup", "not_a_call"]

TITLE_SYSTEM = """You read one financial news headline about stock analysts and return structured fields.

Use only what the headline itself states. Do not guess values that are not stated in the headline; return null instead.

Fields:
- t_firm: the one brokerage or research firm whose call or view the headline reports (e.g. "Goldman Sachs"). null if no firm is named, or if the headline is a roundup of several firms.
- t_company: the company the headline is mainly about, as written (e.g. "Alphabet"). If the headline names several companies, the first one named.
- t_target: the price target in dollars that this one firm set, if the headline states it. null for roundups, for prices that are not a price target, and for targets attributed to "analysts" in general.
- t_prev_target: the previous price target if stated ("from $Y"), else null.
- t_action: raised, lowered, initiated, upgraded, downgraded, reiterated, maintained, or other.
- t_rating: the rating if stated (Buy, Outperform, Overweight, Hold, Neutral, ...), else null.
- t_type: what kind of headline this is:
  official_12m            one firm's price-target or rating action (raise, cut, initiate, upgrade, downgrade, reiterate)
  long_term               a target for a date more than about a year away, a multi-year view, or a market-cap goal
  scenario                a bull, bear or base case, or a conditional price ("could fall to $X if ...")
  single_firm_commentary  about one firm's or one analyst's view, but not a price-target or rating action
                          (e.g. "Microsoft added to Q4 'Tactical Ideas list' at Wells Fargo",
                          "Apple's July App Store revenue up 13%, says UBS", "Analyst Says ...")
  roundup                 covers several analysts or firms, or several companies
                          (e.g. "5 Analysts Explore ...", "These Analysts Cut Price Targets ...",
                          "... From Wall Street's Most Accurate Analysts", "Here Are 10 Top Analyst Forecasts")
  not_a_call              not about an analyst view at all"""

TITLE_SCHEMA = {
    "type": "object",
    "properties": {
        "t_firm": {"type": ["string", "null"]},
        "t_company": {"type": ["string", "null"]},
        "t_target": {"type": ["number", "null"]},
        "t_prev_target": {"type": ["number", "null"]},
        "t_action": {"type": "string", "enum": T_ACTIONS},
        "t_rating": {"type": ["string", "null"]},
        "t_type": {"type": "string", "enum": T_TYPES},
    },
    "required": ["t_firm", "t_company", "t_target", "t_prev_target", "t_action", "t_rating", "t_type"],
    "additionalProperties": False,
}

FIRM_SYSTEM = """You group brokerage and research firm names that refer to the same firm.

You get a list of canonical firm names already in use and a list of new raw names.
For each new raw name, return the canonical name it belongs to: reuse an existing
canonical name when the raw name is the same firm under a different spelling,
abbreviation or legal suffix (e.g. "Citi" -> "Citigroup", "Truist Securities" -> "Truist").
Treat firms that merged or were renamed as different firms; that is decided elsewhere.
If the raw name is a firm not in the list, return a clean canonical name for it.
If the raw name is not a firm at all, return it unchanged."""

FIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "mappings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "raw_name": {"type": "string"},
                    "canonical_firm": {"type": "string"},
                },
                "required": ["raw_name", "canonical_firm"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["mappings"],
    "additionalProperties": False,
}


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


class HaikuClient:
    def __init__(self, cfg: dict, cache_file: Path = LLM_CACHE_FILE):
        llm_cfg = cfg.get("llm", {})
        self.model = llm_cfg.get("model", "claude-haiku-5-5")
        self.effort = llm_cfg.get("effort", "low")
        self.in_cost = float(llm_cfg.get("input_cost_per_mtok", 0.10))
        self.out_cost = float(llm_cfg.get("output_cost_per_mtok", 0.50))
        self.enabled = bool(llm_cfg.get("enabled", True))
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.calls = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.pending = 0              # inputs that needed the LLM but could not get it
        self.unavailable_reason = None if self.enabled else "disabled in config.yaml"
        self._client = None

    # ------------------------------------------------------------------ #
    def _load_cache(self) -> dict:
        cache = {}
        self.cached_usage = {"records": 0, "with_usage": 0, "input_tokens": 0, "output_tokens": 0}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["key"]] = rec["result"]
                    self.cached_usage["records"] += 1
                    if rec.get("usage"):
                        self.cached_usage["with_usage"] += 1
                        self.cached_usage["input_tokens"] += rec["usage"]["input_tokens"]
                        self.cached_usage["output_tokens"] += rec["usage"]["output_tokens"]
        return cache

    def _store(self, key: str, kind: str, inp, result) -> None:
        self.cache[key] = result
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "kind": kind, "model": self.model,
                                "prompt_version": PROMPT_VERSION, "input": inp,
                                "result": result, "usage": getattr(self, "_last_usage", None)}) + "\n")

    @property
    def cached_cost_usd(self) -> float:
        u = self.cached_usage
        return u["input_tokens"] / 1e6 * self.in_cost + u["output_tokens"] / 1e6 * self.out_cost

    @property
    def available(self) -> bool:
        return self.unavailable_reason is None

    @property
    def cost_usd(self) -> float:
        return self.input_tokens / 1e6 * self.in_cost + self.output_tokens / 1e6 * self.out_cost

    def _request(self, system: str, user: str, schema: dict, max_tokens: int):
        """One structured-output request; touches no shared state, so it is safe in threads.
        Returns (parsed JSON or None, usage dict or None, unavailable reason or None)."""
        import anthropic
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": user}],
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            return None, None, f"no usable Claude credentials ({type(e).__name__})"
        except TypeError as e:  # no credentials configured at all
            return None, None, f"no Claude credentials configured ({e})"
        except anthropic.APIConnectionError:
            return None, None, "could not reach the Claude API"
        usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        if response.stop_reason in ("refusal", "max_tokens"):
            return None, usage, None
        text = next((b.text for b in response.content if b.type == "text"), None)
        return (json.loads(text) if text else None), usage, None

    def _ensure_client(self) -> None:
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=6)   # retries 429 / overloaded with backoff

    def _account(self, usage, reason) -> None:
        if reason:
            self.unavailable_reason = reason
        if usage:
            self.calls += 1
            self.input_tokens += usage["input_tokens"]
            self.output_tokens += usage["output_tokens"]
            self._last_usage = usage

    def _call(self, system: str, user: str, schema: dict, max_tokens: int):
        """One structured-output request. Returns parsed JSON, or None if unavailable."""
        if not self.available:
            return None
        self._ensure_client()
        result, usage, reason = self._request(system, user, schema, max_tokens)
        self._account(usage, reason)
        return result

    def prefetch_titles(self, titles, workers: int = 8) -> None:
        """Send every uncached title to Haiku, `workers` at a time, and cache the results.
        Results are stored in input order, so the cache file is the same on every run."""
        todo = list(dict.fromkeys(t for t in titles
                                  if t and _key("title", PROMPT_VERSION, self.model, t) not in self.cache))
        if not todo or not self.available:
            return
        self._ensure_client()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._request, TITLE_SYSTEM, f"Headline: {t}", TITLE_SCHEMA, 1024)
                       for t in todo]
            for title, fut in zip(todo, futures):
                result, usage, reason = fut.result()
                self._account(usage, reason)
                if result is not None:
                    self._store(_key("title", PROMPT_VERSION, self.model, title), "title", title, result)

    # ------------------------------------------------------------------ #
    def parse_title(self, title: str) -> dict | None:
        key = _key("title", PROMPT_VERSION, self.model, title)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        result = self._call(TITLE_SYSTEM, f"Headline: {title}", TITLE_SCHEMA, max_tokens=1024)
        if result is None:
            self.pending += 1
            return None
        self._store(key, "title", title, result)
        return result

    def group_firms(self, canonical_names: list[str], new_names: list[str]) -> dict[str, str] | None:
        if not new_names:
            return {}
        payload = json.dumps({"canonical_names": sorted(canonical_names),
                              "new_raw_names": sorted(new_names)})
        key = _key("firms", PROMPT_VERSION, self.model, payload)
        if key in self.cache:
            self.cache_hits += 1
            result = self.cache[key]
        else:
            result = self._call(FIRM_SYSTEM, payload, FIRM_SCHEMA, max_tokens=16000)
            if result is None:
                return None
            self._store(key, "firms", payload, result)
        return {m["raw_name"]: m["canonical_firm"] for m in result["mappings"]
                if m["raw_name"] in set(new_names)}
