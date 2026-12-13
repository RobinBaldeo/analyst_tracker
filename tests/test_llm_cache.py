"""LLM step without network: caching (spec §3) and how Haiku results merge with regex results."""
from ar.config import load_config
from ar.firms import FirmResolver, seed_firm_map
from ar.llm import HaikuClient
from ar.parse_titles import merge_llm, parse_title

HAIKU_ANSWER = {"t_firm": "Wedbush", "t_company": "Apple", "t_target": 310, "t_prev_target": None,
                "t_action": "raised", "t_rating": None, "t_type": "official_12m"}


def make_client(tmp_path, answer=HAIKU_ANSWER):
    client = HaikuClient(load_config(), cache_file=tmp_path / "llm_cache.jsonl")
    sent = []

    def fake_call(system, user, schema, max_tokens):
        sent.append(user)
        return answer
    client._call = fake_call
    return client, sent


def test_same_title_is_never_sent_twice(tmp_path):
    client, sent = make_client(tmp_path)
    assert client.parse_title("Some headline") == HAIKU_ANSWER
    assert client.parse_title("Some headline") == HAIKU_ANSWER
    assert len(sent) == 1

    # A new client (a rerun) reads the cache from disk and sends nothing.
    rerun, sent_again = make_client(tmp_path)
    assert rerun.parse_title("Some headline") == HAIKU_ANSWER
    assert sent_again == []
    assert rerun.cache_hits == 1


def test_unavailable_llm_counts_pending_and_caches_nothing(tmp_path):
    client, _ = make_client(tmp_path, answer=None)
    assert client.parse_title("Another headline") is None
    assert client.pending == 1
    assert not (tmp_path / "llm_cache.jsonl").exists()


def test_llm_fields_used_only_when_regex_found_nothing():
    resolver = FirmResolver(seed_firm_map())
    unparsed = parse_title("Apple's iPhone 17 cycle looks strong into the holidays", resolver)
    assert unparsed["regex_pattern"] == "none" and unparsed["needs_llm"]
    merged = merge_llm(dict(unparsed), HAIKU_ANSWER)
    assert merged["parsed_by"] == "llm" and merged["t_firm"] == "Wedbush" and merged["t_target"] == 310

    parsed = parse_title("Apple price target raised to $270 from $260 at JPMorgan", resolver)
    merged = merge_llm(dict(parsed), {**HAIKU_ANSWER, "t_type": "long_term"})
    assert merged["parsed_by"] == "regex"
    assert merged["t_firm"] == "JPMorgan" and merged["t_target"] == 270   # regex values kept
    assert merged["t_type"] == "long_term"                                # only t_type from Haiku

    # Haiku may not turn a regex-read target headline into commentary.
    merged = merge_llm(dict(parsed), {**HAIKU_ANSWER, "t_type": "single_firm_commentary"})
    assert merged["t_type"] == "official_12m"


def test_no_title_and_unreadable_rows_still_get_values():
    resolver = FirmResolver(seed_firm_map())
    empty = merge_llm(parse_title("", resolver), None)
    assert (empty["t_type"], empty["regex_pattern"], empty["parsed_by"]) == ("no_title", "no_title", "none")
    unread = merge_llm(parse_title("Why Apple Shares Are Falling Today", resolver), None)
    assert (unread["t_type"], unread["regex_pattern"], unread["parsed_by"]) == ("official_12m", "none", "none")
