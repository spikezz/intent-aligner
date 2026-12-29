"""Exercise replay publication with a real journal and an interrupted writer."""

from __future__ import annotations

import base64
import json
import os
import re
import zlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from intent_aligner.live import Snapshots
from intent_aligner.llm import CallLog, CallRecord, CallStarted, producer_identity
from intent_aligner.packing import pack
from intent_aligner.replay import Page, journal_calls, parse_run, render
from intent_aligner.saved_run import Assignment, UnitRef
from intent_aligner.segment import MessageSegments, Segment


def unpack_page(data: bytes | str) -> Page:
    """Reconstruct a snapshot independently from the live response or the offline scripts."""
    chunks = (
        json.loads(data)
        if isinstance(data, bytes)
        else re.findall(r'<script>packed\("(\w+)","([^"]+)"\)</script>', data)
    )
    index, *rest = [
        (kind, json.loads(zlib.decompress(base64.b64decode(encoded, validate=True), wbits=-15)))
        for kind, encoded in chunks
    ]
    assert index[0] == "index"
    page = index[1]
    columns = page.pop("calls")
    dictionary: list[str] = []
    calls: list[dict[str, object]] = []
    for kind, values in rest:
        if kind == "lines":
            assert not calls and len(values) <= page["line_chunk_size"]
            dictionary.extend(values)
            continue
        assert kind == "details" and len(values) <= page["block_size"]
        assert len(calls) % page["block_size"] == 0
        sequence: list[str] = []
        for row in values:
            start = len(sequence)
            ops = iter(row.pop("prompt"))
            for a, n in zip(ops, ops, strict=True):
                if a < 0:
                    assert n >= 2 and -a - 1 + n <= len(sequence)
                    sequence.extend(sequence[-a - 1 : -a - 1 + n])
                else:
                    assert 0 < n <= len(dictionary) - a
                    sequence.extend(dictionary[a : a + n])
            call = {name: column[len(calls)] for name, column in columns.items()}
            calls.append(dict(call, **row, prompt="".join(sequence[start:])))
    assert all(len(column) == len(calls) for column in columns.values())
    return Page.model_validate(dict(page, calls=calls))


def rendered(page: Page) -> str:
    """Browser tests inject assertions into the complete offline file."""
    return "".join(render(pack(page), None))


def make_run(directory: Path) -> Path:
    directory.mkdir()
    (directory / "extract").mkdir()
    (directory / "run.sh").write_text(
        f"cd {directory}\npython -m intent_aligner.extract claude-demo.jsonl --backend hive "
        "--model demo --digests digests.jsonl --segments segments.jsonl --out extract\n"
    )
    record = {
        "type": "user",
        "origin": {"kind": "human"},
        "uuid": "demo-msg",
        "sessionId": "demo",
        "timestamp": "2000-01-01T00:00:00+00:00",
        "message": {"role": "user", "content": "Run tests."},
    }
    (directory / "claude-demo.jsonl").write_text(json.dumps(record) + "\n")
    return directory


SEG_PROMPT = "<header>\n{}\n</header>\n\n<已处理>\n\n</已处理>\n\n<剩余>\nRun tests.\n</剩余>\n\n这是第 1 轮。上一轮展开的编号：无。"
SYSTEM = "Choose evidence."


def start_event(
    call_id: str,
    directory: Path,
    *,
    ask: str = "expand_SEG",
    subject: str = "message:demo-msg:0",
    prompt: str = SEG_PROMPT,
) -> CallStarted:
    """A hive call's start line, with the request its transcript holds before the reply."""
    transcript = directory / "hive" / f"{call_id}.jsonl"
    transcript.parent.mkdir(exist_ok=True)
    request = {"type": "request", "model": "demo", "prompt": prompt, "system_prompt": SYSTEM}
    transcript.write_text(json.dumps(request) + "\n")
    return CallStarted(
        call_id=call_id,
        ask=ask,
        subject=subject,
        started=datetime.now(UTC),
        pid=os.getpid(),
        producer=producer_identity(os.getpid()),
        model="demo",
        transcript=str(transcript),
    )


def test_refresh_tracks_an_unfinished_call_and_detects_writer_exit(tmp_path: Path) -> None:
    from unittest.mock import patch

    directory = make_run(tmp_path / "demo")
    output = directory / "replay.html"
    state = Snapshots(directory, output)
    journal = CallLog(path=directory / "extract" / "calls.jsonl")
    first = start_event("first", directory)
    journal.write(first)
    state.refresh()
    page = unpack_page(state.data)
    assert len(page.calls) == 1 and page.calls[0].verdict == "running"
    assert page.jobs[0].id == "message:demo-msg:0"
    assert unpack_page(output.read_text()) == page == unpack_page(state.html.decode())
    assert b'<html lang="zh" data-replay-live>' in state.html
    assert '<html lang="zh" data-replay-live>' not in output.read_text()
    state.refresh()
    assert state.revision == 1
    with (
        patch("intent_aligner.live.producer_identity", return_value=None),
        patch("intent_aligner.replay.producer_identity", return_value=None),
    ):
        state.refresh()
        assert unpack_page(state.data).calls[0].verdict == "interrupted"
    assert state.revision == 2
    journal.write(
        CallRecord(
            call_id="first",
            ask=first.ask,
            subject=first.subject,
            started=first.started,
            ended=datetime.now(UTC),
            transcript=None,
            error="offline failure",
        )
    )
    state.refresh()
    calls = unpack_page(state.data).calls
    assert len(calls) == 1 and calls[0].verdict == "failed"


def test_interleaved_workers_and_incomplete_trailing_write(tmp_path: Path) -> None:
    log = CallLog(path=tmp_path / "calls.jsonl")
    a = start_event("a", tmp_path)
    b = start_event("b", tmp_path)
    log.write(a)
    log.write(b)
    log.write(
        CallRecord(
            call_id="b",
            ask=b.ask,
            subject=b.subject,
            started=b.started,
            ended=b.started,
            transcript=None,
            error="offline failure",
        )
    )
    with log.path.open("ab") as f:
        f.write(b'{"event":')
    pairs = journal_calls(log.path)
    assert pairs[0] == (a, None) and pairs[1][0] == b
    assert pairs[1][1] is not None and pairs[1][1].call_id == "b"


def test_offline_browser_moves_between_retry_and_expanded_evidence(tmp_path: Path) -> None:
    from intent_aligner.extract import header_block
    from intent_aligner.intent import Intent
    from intent_aligner.replay import build_page, parse_run
    from intent_aligner.window import CallDigest, ThinkingDigest

    directory = make_run(tmp_path / "browser")
    log = CallLog(path=directory / "extract" / "calls.jsonl")
    start = start_event("demo", directory)
    tool = {
        "type": "assistant",
        "uuid": "tool-msg",
        "sessionId": "demo",
        "timestamp": start.started.isoformat(),
        "message": {
            "role": "assistant",
            "model": "demo",
            "content": [
                {"type": "thinking", "thinking": "🧪<check>"},
                {"type": "tool_use", "id": "demo-tool", "name": "Read", "input": {}},
                {"type": "thinking", "thinking": "x" * 601},
            ],
        },
    }
    with (directory / "claude-demo.jsonl").open("a") as source:
        print(json.dumps(tool), file=source)
    digest = CallDigest(
        tool_use_id="demo-tool",
        intents=[Intent(text="Check", evidence="check", explicit=True, note="")],
        targets="demo",
    )
    (directory / "digests.jsonl").write_text(
        digest.model_dump_json()
        + "\n"
        + ThinkingDigest(uuid="tool-msg", summaries=["🧪<check>"]).model_dump_json()
        + "\n"
    )
    log.write(
        start_event(
            "pending-result",
            directory,
            ask="result",
            subject="tool:demo-tool",
            prompt="<结果>\n\n<header>\nsample only\n</header>\n</结果>",
        )
    )
    node = {"type": "intent", "actor": "user", "label": "Test"}
    edge: dict[str, object] = {
        "from": "I001",
        "to": "I002",
        "relation": "serves",
        "evidence": "E001",
    }
    base: dict[str, object] = {
        "graphs": {
            "T001": {"nodes": {"I001": node, "I002": node}, "edges": [edge]},
            "T002": {"nodes": {"I003": node}, "edges": []},
        }
    }
    for n, (ask, feedback, reply) in enumerate(
        [
            ("expand_SEG", "", "invalid"),
            ("expand_SEG", " retry", '{"need":["E001"]}'),
            ("expand_SEG", "", '{"need":[]}'),
            ("segment", "", '{"intents":[{"text":"Run tests."}]}'),
        ]
    ):
        if n >= 2:
            edge.update(evidence="Run tests.", expanded_round=1)
        prompt = (
            "🦁\n"
            + SEG_PROMPT.replace("<header>\n{}\n</header>\n\n", "")
            + "\n\n"
            + header_block(base)
        ).replace("第 1 轮", "第 2 轮" if n >= 2 else "第 1 轮")
        if feedback:
            prompt += "\n\n" + feedback
        transcript = directory / f"answer-{n}.jsonl"
        transcript.write_text(
            json.dumps(
                {
                    "type": "request",
                    "system_prompt": f"System {n}",
                    "prompt": prompt,
                    "model": "demo",
                    "json_schema": {"title": f"Schema {n}"},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "type": "response",
                    "status": 200,
                    "body": {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]},
                }
            )
            + "\n"
        )
        log.write(
            CallRecord(
                call_id=str(n),
                ask=ask,
                subject=start.subject,
                started=datetime.now(UTC),
                ended=datetime.now(UTC),
                transcript=str(transcript),
            )
        )
    page = rendered(build_page(parse_run(directory)))
    verify = """<script>
    (async () => {
    try {
      const cells=[...document.querySelectorAll('#dag rect[data-call]')];
      if(cells.length!==4 || document.querySelectorAll('#dag line.retries').length!==1) throw Error('retry');
      const segment=document.querySelector('#dag rect.node[data-id^="message:"]');
      if(!segment || Number(segment.getAttribute('width'))<30) throw Error('segment');
      cells[1].dispatchEvent(new PointerEvent('pointerover',{bubbles:true}));
      if(!cells[1].querySelector('title').textContent.includes('要 E001')) throw Error('expansion tooltip');
      for(const [i,cell] of cells.entries()) {
        cell.dispatchEvent(new MouseEvent('click',{bubbles:true}));
        if(!document.getElementById('request').textContent.includes('System '+i)
          || !document.getElementById('reply').textContent.includes('Schema '+i)) throw Error('request settings');
        const cy=document.getElementById('bench')._cyreg.cy;
        const edge=cy.edges();
        if(cell.getAttribute('stroke-width')!=='2' || edge.length!==1) throw Error('frame');
        if(edge.data('evidence')!==(i<2?'E001':'Run tests.')) throw Error('evidence');
        if(i===1 && [...document.querySelectorAll('#request mark')].map(m=>m.textContent).join('').trim()!=='retry') throw Error('Unicode feedback');
        const orphan=cy.getElementById('I003');
        orphan.emit('dbltap');
        if(!orphan.selected()) throw Error('isolated node focus');
        const centre=cy.getElementById('I001');
        centre.emit('dbltap');
        if(!centre.selected()) throw Error('multi-topic focus');
        if(cy.edges('.answer').length!==(i===1?1:0)) throw Error('evidence request overlay');
        if(cy.nodes('.answer').length!==(i===3?1:0)) throw Error('future answer');
      }
      const timeline=document.getElementById("timeline");
      if(timeline.childElementCount) throw Error("timeline loaded early");
      function open(details) {
        return new Promise(resolve => {
          details.addEventListener("toggle",resolve,{once:true});
          details.open=true;
        });
      }
      await open(timeline.parentElement);
      const thoughts=timeline.querySelectorAll('.thought');
      if(thoughts.length!==2 || !thoughts[0].open || thoughts[1].open) throw Error('thinking timeline');
      if(thoughts[0].querySelector("pre")?.textContent!=="🧪<check>" || thoughts[1].querySelector("pre"))
        throw Error("thought bodies");
      await open(thoughts[1]);
      if(thoughts[1].querySelector("pre")?.textContent!=="x".repeat(601)) throw Error("long thought");
      const result=document.querySelector('#dag rect.node[data-id="tool:demo-tool"][data-ask="result"]');
      if(!result) throw Error('pending L1 result');
      result.dispatchEvent(new MouseEvent('click',{bubbles:true}));
      if(document.querySelector('#unit .thought mark')?.textContent!=='check') throw Error('thinking evidence');
      if(!result.classList.contains('running') || !document.querySelector('#verdict .verdict-running')
        || document.getElementById('bench')._cyreg.cy.edges().length) throw Error('pending L1 frame');
      const slider = document.getElementById("slider");
      slider.value = slider.max;
      slider.dispatchEvent(new Event("input"));
      if (document.getElementById("ftitle").textContent !== "到目前为止的完整图谱"
        || document.getElementById("fmeta").textContent !== "还有单元没有处理完，图里是已经提交的结果。"
        || document.getElementById("bench")._cyreg.cy.elements().length) throw Error("unfinished overview");
      document.body.dataset.testResult='ok';
    } catch(e) {document.body.dataset.testResult=String(e);}
    })();
    </script>"""
    check_browser(tmp_path, page, verify, virtual_time_ms=2000)


@pytest.mark.parametrize("finished", [False, True])
def test_browser_live_follows_the_latest_call_until_finished(
    tmp_path: Path, finished: bool
) -> None:
    directory = make_run(tmp_path / "live")
    run = parse_run(directory)
    if finished:
        segment = Segment(start=0, end=10, text="Run tests.", intents=[], attempts=1)
        message = MessageSegments(uuid="demo-msg", segments=[segment])
        run.segments.write_text(message.model_dump_json() + "\n")
        record = Assignment(
            unit=UnitRef(kind="user_segment", uuid="demo-msg", chars=(0, 10)),
            topic=None,
            attempts=0,
            placeholder=True,
        )
        (run.extract / "assignments.jsonl").write_text(record.model_dump_json() + "\n")
    else:
        CallLog(path=run.extract / "calls.jsonl").write(start_event("pending", directory))
    state = Snapshots(directory, directory / "replay.html")
    state.refresh()
    assert unpack_page(state.data).finished is finished
    check_browser(
        tmp_path,
        state.html.decode(),
        """<script>
    const slider = document.getElementById("slider");
    const latest = document.getElementById("follow").checked && slider.value === slider.max;
    const ok = PAGE.finished
      ? slider.max === "1" && document.getElementById("badge").textContent === "完成"
      : slider.max === "0" && document.querySelector("#verdict .verdict-running");
    document.body.dataset.testResult = latest && ok ? "ok" : "wrong live frame";
    </script>""",
    )


def check_browser(tmp_path: Path, page: str, verify: str, *, virtual_time_ms: int = 10_000) -> None:
    """Run the assertions inside the same offline page a reader opens."""
    import shutil
    import subprocess

    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        pytest.skip("a Chromium browser is required for the interactive SVG check")
    path = tmp_path / "check.html"
    if '<div id="replay-app"' in page:
        code = verify.strip().removeprefix("<script>").removesuffix("</script>")
        listener = (
            '<script>document.addEventListener("replay-ready", () => {\n'
            + code
            + "\n}, {once:true});</script>"
        )
        path.write_text(page.replace("<body>", "<body>" + listener, 1))
    else:
        path.write_text(page.replace("</body>", verify + "</body>"))
    result = subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--disable-background-networking",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'chrome'}",
            f"--virtual-time-budget={virtual_time_ms}",
            "--dump-dom",
            path.as_uri(),
        ],
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr.decode()[-500:]
    outcome = re.search(rb'data-test-result="([^"]*)"', result.stdout)
    assert outcome and outcome[1] == b"ok", outcome[1] if outcome else result.stderr[-500:]


def test_live_snapshot_with_a_partial_checkpoint_at_startup(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "torn")
    segments = directory / "segments.jsonl"
    segments.write_bytes(b'{"uuid":"demo-msg","segments":[')
    state = Snapshots(directory, directory / "replay.html")
    state.refresh()
    assert unpack_page(state.data).calls == []
    with segments.open("ab") as f:
        f.write(b'{"start":0,"end":10,"text":"Run tests.","intents":[],"attempts":1}]}\n')
    state.refresh()
    assert state.revision == 2


def test_next_call_is_read_after_writer_resumes_a_torn_journal(tmp_path: Path) -> None:
    journal = CallLog(path=tmp_path / "calls.jsonl")
    first, second = start_event("one", tmp_path), start_event("two", tmp_path)
    journal.write(first)
    with journal.path.open("ab") as f:
        f.write(b'{"event":"started","call_id":"lost","prompt":"')
    journal.write(second)
    assert journal_calls(journal.path) == [(first, None), (second, None)]


def test_live_result_with_missing_transcript_has_no_accepted_answer(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "missing")
    journal = CallLog(path=directory / "extract" / "calls.jsonl")
    first = start_event("lost", directory)
    journal.write(first)
    journal.write(
        CallRecord(
            call_id=first.call_id,
            ask=first.ask,
            subject=first.subject,
            started=first.started,
            ended=first.started,
            transcript=str(directory / "missing.jsonl"),
        )
    )
    state = Snapshots(directory, directory / "replay.html")
    state.refresh()
    (call,) = unpack_page(state.data).calls
    assert call.verdict == "unavailable" and call.reply is None
    transcript = directory / "missing.jsonl"
    transcript.write_text(
        json.dumps(dict(type="request", model=first.model, prompt=SEG_PROMPT, system_prompt=SYSTEM))
        + "\n"
    )
    state.refresh()
    assert unpack_page(state.data).calls[0].verdict == "unavailable"
    with transcript.open("a") as stream:
        print(
            json.dumps(
                dict(
                    type="response",
                    status=200,
                    body={
                        "choices": [
                            {"message": {"content": '{"need":[]}'}, "finish_reason": "stop"}
                        ]
                    },
                )
            ),
            file=stream,
        )
    state.refresh()
    assert unpack_page(state.data).calls[0].verdict == "accepted"


def test_segmentation_compression_belongs_to_its_speech_offset(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "compress")
    log = CallLog(path=directory / "extract" / "calls.jsonl")
    first = start_event(
        "r", directory, ask="round", subject="message:demo-msg:2", prompt="Summarize tools"
    )
    log.write(first)
    log.write(start_event("s", directory, subject=first.subject))
    state = Snapshots(directory, directory / "replay.html")
    state.refresh()
    page = unpack_page(state.data)
    assert [(c.stage, c.subject) for c in page.calls] == [("SEG", first.subject)] * 2
    assert len([j for j in page.jobs if j.id == first.subject]) == 1


def test_complete_journal_event_without_newline_survives_resume(tmp_path: Path) -> None:
    log = CallLog(path=tmp_path / "calls.jsonl")
    first, second = start_event("first", tmp_path), start_event("second", tmp_path)
    log.path.write_bytes(first.model_dump_json().encode())
    log.write(second)
    assert journal_calls(log.path) == [(first, None), (second, None)]


def test_serve_retries_an_incomplete_first_snapshot_before_serving(tmp_path: Path) -> None:
    from unittest.mock import patch

    from intent_aligner import live

    directory = make_run(tmp_path / "retry")
    output = directory / "replay.html"
    run = parse_run(directory)
    with (
        patch.object(live, "ThreadingHTTPServer") as server,
        patch.object(
            live, "parse_run", side_effect=[ValueError("incomplete"), OSError("busy"), run]
        ) as read,
    ):

        def check_page() -> None:
            assert read.call_count == 3
            assert output.is_file()

        serving = server.return_value.__enter__.return_value.serve_forever
        serving.side_effect = check_page
        live.serve(directory, output, 0)
        serving.assert_called_once_with()
