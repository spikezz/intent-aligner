"""First-round user prompts captured from 26979b4, including expansion and both SEG and B variants."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from intent_aligner import compress, extract
from intent_aligner.llm import Ask
from intent_aligner.settle import Reviewable
from intent_aligner.store import Stores
from intent_aligner.units import AIThinking, Item, UserSignal
from intent_aligner.window import Digests
from tests.test_compress import _call_answer, _result_answer, _round_answer
from tests.test_extract import (
    _all_new,
    _new_then_first,
    _no_edges,
    _no_links,
    _no_need,
    _no_outcomes,
    _no_outcomes_summary,
    _no_repeats,
    _no_signal_intents,
    _one_aggregate,
    _pushed,
)
from tests.test_segment import _confirm, _whole_rest
from tests.test_standing import rule
from tests.test_window import _call, _result, _source, _user


def test_first_prompts() -> None:
    sent: dict[str, list[str]] = defaultdict(list)
    reviews: dict[str, list[str]] = defaultdict(list)

    def capture(name: str, ask: Ask) -> Ask:
        def send(prompt: str) -> str:
            sent[name].append(prompt)
            return ask(prompt)

        return send

    def model(name: str, ask: Ask) -> Reviewable:
        def check(prompt: str) -> str:
            reviews[name].append(prompt)
            return _confirm(prompt)

        return Reviewable(ask=capture(name, ask), review=check)

    items: list[Item] = [
        rule("r", "Rule"),
        _user("u", "Start"),
        _pushed("p"),
        _call("a"),
        _result("a"),
        _call("b"),
        _result("b"),
        UserSignal(source=_source("s"), signal="interrupt", text="Stop", tool_use_id=None),
        _user("v", "More"),
        AIThinking(source=_source("t"), text="思考" * 320),
        rule("r2", "More rules"),
    ]
    digests = Digests()
    list(
        compress.compress_conversation(
            items, digests, model("call", _call_answer), model("result", _result_answer), len, 1
        )
    )
    compress.summarize_trajectory(None, ["things"], model("round", _round_answer), len, "test")
    asks = extract.Asks(
        topic=model("topic", _new_then_first([])),
        signal=model("signal", _no_signal_intents),
        registry=model("registry", _all_new),
        aggregate=model("aggregate", _one_aggregate),
        tool_intent=model("tool_intent", _no_repeats),
        relation=model("relation", _no_edges),
        step_relation=model("step_relation", _no_edges),
        standing=model("standing", _no_links),
        outcome=model("outcome", _no_outcomes),
        outcome_summary=model("outcome_summary", _no_outcomes_summary),
        outcome_update=model("outcome_update", _no_outcomes_summary),
        round=model("round", _round_answer),
        segment=model("segment", _whole_rest),
        rule_segment=model("rule_segment", _whole_rest),
        rule_registry=model("rule_registry", _all_new),
        expand={
            letter: capture("expand_" + letter, _no_need) for letter in extract.EXPANSION_PROMPTS
        },
    )
    stores = Stores(merged_file="demo", items=items)
    list(extract.extract_units(items, {}, digests, [], [], asks, len, stores, 2))
    for name, prompts in sent.items():
        if not name.startswith("expand_"):
            assert len(reviews[name]) == 2 * len(prompts), name
    first = {name: prompts[0] for name, prompts in sent.items()}
    first["thinking"] = sent["result"][-1]
    assert {
        name: hashlib.sha256(prompt.encode()).hexdigest() for name, prompt in first.items()
    } == {
        "call": "108254c8cbd8a1e589c75a04c39054b917a06d2c2255bece8c049486907fb5f4",
        "result": "d27b96d5340727e4e82dac3938f7dc332d4836b398a7eb0e61324e323ac21cdf",
        "round": "1350574ee994acd114e6b54252eb96c5fe04cf71a8cc0c09a71c536a1113cf2f",
        "rule_segment": "892806be43286a79f5597f5d9b620b355b3eb5bb8a095b0cc79d40f2acb86ce9",
        "rule_registry": "9edd238e2de459196f2914698b93be792e1e8c6a97582970bd9708d884dfc247",
        "topic": "f00605fc31a846de6aaf1880847e83ecf2811363e82d2f929bcaea94a969ac1d",
        "relation": "c916e431d6797bb283f28fa49a089083da2bed7a2102b89850b5ec40851e77da",
        "standing": "c50c07f4caec0b9a44f51a99112a2d565a348142ef0622f2e762c20f4999f09a",
        "outcome_summary": "36ed56840289064fb72158514ce29c0d2ce153bdc9bed50e8115da811ebdfd19",
        "expand_T": "f732f31d386c2370901ec6c6415710e5059bcba12da8797549abd92d85860dc2",
        "expand_G": "377eb9efbb044af3094cd68c95b8e4a7bbd1e3e087812e7b3d5242a9abda8ca6",
        "aggregate": "f52e8eae3fe9487c2eb2712f5e0c925f5c8db67432fecd0d9f7878aa3c153111",
        "expand_C": "938c8080e063287e92cd8de87a5ca74ad88a314f8c86354e2af3edc0c5cf4474",
        "expand_D": "1388849a9a18900e7e736c5ead3ff427ec254eb5ecee95cc484b4a878147742a",
        "outcome": "aa9f22c49fb445557cb8ad623cc10a9a8e3e5226a51128fcdb1283aa76d48b93",
        "expand_L": "e51a8bf2a7e6acbd52449be3df248e2513224c88911b75d5b405f05cf3e57a00",
        "tool_intent": "47bf57068a7a566d1df685dbe5da7abe2b8dc2d479aa9c72078946671310f7d1",
        "step_relation": "71b179855f3effdb7fa23a50b57df10cd3e3a8840aa1b02895444f99e60993be",
        "outcome_update": "1f86afc3d7873af1fde491fa720500129524fa654fa37b5f57d418dfb8778b90",
        "expand_A": "1d949a5aef968f88e8cf1de10a275886b2743590b73b22536821cdb22d7ca8a1",
        "signal": "28d4f6808c9363c432cd83b5e53fa39b09b0994d8951d8bcaed15a8f5d6587e4",
        "expand_SEG": "9feb7d61ab85558e8f14bc232820e7b0c564072eeead767fb94087d80689d511",
        "expand_B": "eb35f7bd315530c56e581dd000e81af61ebab94d536324b7bb0948cb1d7837b9",
        "registry": "7541b262c89e5c5b6eea0e7b975927dbf572cadf7b0cb755081d5e8756d407f3",
        "segment": "51b38ec2aa07fc4e56d454cc91e418b730237a66474569200c5a30f275a0df81",
        "thinking": "b81b179ceef627e2036d53f5377e64805e1aba7084691c3789f8de24094ec937",
    }
