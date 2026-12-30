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
        "outcome_summary": "55db86c7727b29a3ed0c447f189d4fd76b754f0860073143058f107122442b21",
        "expand_T": "9a8dc320f6da0de6310dea28539e41de9f7042d1053f5c8cc7e6a14ca3a9aa8b",
        "expand_G": "b0142826a58cbea1fcfa7bb879c11766903637f4a69e78b7e51df7130091d1da",
        "aggregate": "f0ebe33df16ce1e96470dcc73009ca21fe943d9e52a276fbbc6774dd785f3b2d",
        "expand_C": "064f22f228bf4bc97fc9e48bde67aa9ffd08d4f76d76c1bb6f2f2aa9d32433e2",
        "expand_D": "8c2725e4749703eaf2d18210ca17f9ffd1441c78a2ab1950fbb998d9e29f1f0e",
        "outcome": "a91568c2ee88fdb93e33d679e81de7143d56a8b3f77e77007d3692d032c6ae30",
        "expand_L": "e7cee5abdef66366690452ac0b09313719511b2f711f7c76bf1f33035a38bdd3",
        "tool_intent": "fde40f76696bce67ce745eefa03d1f86a0a83c626f4d1943bd72413fdeee16b7",
        "step_relation": "5a14316892d015fdf2cabba85ecae856ddcdba2012d23162481e6b0ef294f6ae",
        "outcome_update": "b43bde24a2f17528830b9e51c3058c9c0fea9751b11a4dad15e1fb9c2eaff720",
        "expand_A": "f598ae60608b6b1b54e3bddb14ba11dc46a57219d061b811418e887b0a537f71",
        "signal": "61317949bfe29694d5ab704d55fbd79928ff392a0a0fc3093e5144785f80416d",
        "expand_SEG": "db4ceea0f308eeec20160bb4401bb95bca380ddadcfddedeee3303668ccfbf52",
        "expand_B": "aacb13a76c84285a62380ea2f962bb67a0e986a3eb7abcc3c33e1b5c55a48fe9",
        "registry": "43e2727de5d63954d9c13e628eeaac6aacd5faf5574d1f8a80a8ec9d0e155c13",
        "segment": "51b38ec2aa07fc4e56d454cc91e418b730237a66474569200c5a30f275a0df81",
        "thinking": "b81b179ceef627e2036d53f5377e64805e1aba7084691c3789f8de24094ec937",
    }
