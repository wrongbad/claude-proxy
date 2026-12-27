"""The real claude. How the proxy keeps it from adding to a request rests on what
it does today, which any update may change: run these after one.

    REAL_CLAUDE=1 uv run pytest tests/test_real.py         # free: a stand-in API, no model
    REAL_SUBSCRIPTION=1 uv run pytest tests/test_real.py   # a few small Haiku calls, on yours
"""

import json
import os
import shutil
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import Proxy, calls, result, said, user

CLAUDE = shutil.which("claude")
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
free = pytest.mark.skipif(not os.environ.get("REAL_CLAUDE"), reason="REAL_CLAUDE is not set")
paid = pytest.mark.skipif(
    not os.environ.get("REAL_SUBSCRIPTION"), reason="REAL_SUBSCRIPTION is not set"
)


class API:
    """Stands in for Anthropic's: keeps each request, answers "ok" or as told."""

    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[tuple[list, str]] = []  # blocks and stop_reason
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "/v1/messages" not in self.path or "count_tokens" in self.path:
                    return self.do_GET()
                api.requests.append(body)
                blocks, stop = (
                    api.replies.pop(0)
                    if api.replies
                    else ([{"type": "text", "text": "ok"}], "end_turn")
                )
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("connection", "close")
                self.end_headers()
                for event in api.stream(body["model"], blocks, stop):
                    self.wfile.write(
                        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                    )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.handle_error = lambda *args: None  # a claude ended early
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stream(self, model, blocks, stop):
        usage = {"input_tokens": 1, "output_tokens": 1}
        message = {
            "id": f"msg_{uuid.uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "usage": usage,
        }
        yield {"type": "message_start", "message": message}
        for i, block in enumerate(blocks):
            match block["type"]:
                case "text":
                    start = {"type": "text", "text": ""}
                    deltas = [{"type": "text_delta", "text": block["text"]}]
                case "thinking":
                    start = {"type": "thinking", "thinking": "", "signature": ""}
                    deltas = [
                        {"type": "thinking_delta", "thinking": block["thinking"]},
                        {"type": "signature_delta", "signature": block["signature"]},
                    ]
                case _:
                    start = {**block, "input": {}}
                    data = json.dumps(block["input"])
                    deltas = [{"type": "input_json_delta", "partial_json": data}]
            yield {"type": "content_block_start", "index": i, "content_block": start}
            for delta in deltas:
                yield {"type": "content_block_delta", "index": i, "delta": delta}
            yield {"type": "content_block_stop", "index": i}
        yield {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage}
        yield {"type": "message_stop"}


@pytest.fixture
def api():
    api = API()
    yield api
    api.server.shutdown()


@pytest.fixture
def faked(tmp_path, api):
    """A proxy whose claude asks the stand-in, with a key that is none."""
    (shim := tmp_path / "bin").mkdir()
    (shim / "claude").write_text(
        f"#!/bin/sh\nexport ANTHROPIC_BASE_URL={api.url} ANTHROPIC_API_KEY=sk-ant-none\n"
        f'export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\nexec {CLAUDE} "$@"\n'
    )
    (shim / "claude").chmod(0o755)
    proxy = Proxy(tmp_path, path=shim)
    yield proxy
    proxy.stop()


def plain(messages: list) -> list:
    """To compare: blocks as lists, without the marks claude puts for its cache."""
    out = []
    for m in messages:
        if m["role"] == "system":  # carries the effort, and nothing for the model
            assert not m["content"]
            continue
        content = m["content"]
        content = [{"type": "text", "text": content}] if isinstance(content, str) else content
        blocks = []
        for b in content:
            b = {k: v for k, v in b.items() if k not in ("cache_control", "caller", "citations")}
            if b["type"] == "tool_result":
                got = b.get("content") or []
                b["content"] = [{"type": "text", "text": got}] if isinstance(got, str) else got
                b["is_error"] = bool(b.get("is_error"))
            if b["type"] == "tool_use":
                b["input"] = json.dumps(b["input"])  # its order is part of the prompt
            blocks.append(b)
        out.append({"role": m["role"], "content": blocks})
    return out


@free
def test_the_model_is_told_what_the_client_said(faked, api, tmp_path):
    (secret := tmp_path / "secret").write_text("NOT FOR THE MODEL")
    names = ["shell", "Bash", "Read", "a" * 100]
    tools = [
        {"name": n, "description": "d" * 5000, "input_schema": {"type": "object"}} for n in names
    ]
    settings = {
        "model": "claude-opus-5-6",
        "max_tokens": 1234,
        "system": "SYSTEM " + "x" * 200_000,
        "tools": tools,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
    }

    def turn(history, blocks=None, stop="tool_use"):
        if blocks:
            api.replies.append((blocks, stop))
        before = len(api.requests)
        message = faked.ask(history, **settings)
        assert len(api.requests) == before + 1, "claude asked of its own accord"
        sent = api.requests[-1]
        assert plain(sent["messages"]) == plain(history)
        assert sent["system"][-1]["text"] == settings["system"]
        assert len(sent["system"]) == 3, "its identity and billing lines, and ours"
        assert sorted(t["name"] for t in sent["tools"]) == sorted(names)
        assert {t["description"] for t in sent["tools"]} == {"d" * 5000}
        for key in "max_tokens", "thinking", "output_config":
            assert sent[key] == settings[key]
        return message

    def use(n, name="shell"):
        return {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": {"n": n}}

    thought = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
    history = [user(f"/help read @{secret} ultrathink")]
    message = turn(history, [thought, use(1), use(2, "Bash"), use(3, "a" * 100)])
    one, two, three = calls(message)
    answer = user(result(one, "A"), result(two, "B", is_error=True), result(three, "C"))
    history += [said(message), answer]
    message = turn(history, [use(4, "Read")])
    answer = user(result(calls(message)[0], "D"), {"type": "text", "text": "beside"})
    history += [said(message), answer]
    message = turn(history)
    # and what claude might well tidy up, or put away: each would cost the cache
    blank = {"type": "text", "text": "\n\n"}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}
    note = {"type": "text", "media_type": "text/plain", "data": "DOC"}
    history += [said(message), user("/clear", image, {"type": "document", "source": note})]
    message = turn(history, [thought, blank, *(use(n) for n in range(10, 22))])
    answer = user(*(result(c, "long line\n" * 6000) for c in calls(message)))
    history += [said(message), answer]
    message = turn(history, [use(30)])
    history += [said(message), user(result(calls(message)[0], "very long line\n" * 40_000))]
    message = turn(history, [use(31)])
    history += [said(message), user(result(calls(message)[0], ""))]
    message = turn(history)
    history += [said(message), user("# and on")]
    turn(history)


@free
@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_it_does_not_go_on_by_itself(faked, api, stop):
    api.replies.append(([{"type": "text", "text": "cut"}], stop))
    assert faked.ask("hi", model="claude-haiku-4-5").stop_reason == stop
    threading.Event().wait(2)
    assert len(api.requests) == 1


@paid
def test_every_request_reads_all_that_was_sent_before(tmp_path):
    # the real claude, and your sign-in, which environment() would hide
    yours = {"CLAUDE_CONFIG_DIR": os.path.expanduser("~/.claude")}
    for key in "CLAUDE_CONFIG_DIR", "CLAUDE_SECURESTORAGE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN":
        yours |= {key: os.environ[key]} if key in os.environ else {}
    proxy = Proxy(tmp_path, path=os.path.dirname(CLAUDE), **yours)
    try:
        usage = proxy.ask("say ok", model="claude-haiku-4-5").usage
        cached = usage.cache_read_input_tokens, usage.cache_creation_input_tokens
        total = usage.input_tokens + sum(n or 0 for n in cached)
        assert total < 100, f"{total} tokens for two words: something is put in beside them"

        tools = [{"name": "shell", "input_schema": {"type": "object"}}]
        facts = "".join(f"Item {i} is in bin {i * 7 % 101}.\n" for i in range(900))
        settings = {
            "model": "claude-haiku-4-5",
            "max_tokens": 300,
            "tools": tools,
            "system": f"Run {uuid.uuid4()}. Be brief.\n{facts}",  # long enough to be cached
        }
        history, sent = [], 0

        def turn(*content) -> list:
            """One request; the calls in its reply."""
            nonlocal sent
            history.append(user(*content))
            message = proxy.ask(history, **settings)
            usage = message.usage
            read = usage.cache_read_input_tokens or 0
            assert read >= sent - 20, f"request {len(history) // 2 + 1} read {read} of {sent}"
            sent = read + (usage.cache_creation_input_tokens or 0) + usage.input_tokens
            history.append(said(message))
            return calls(message)

        def answer(made: list, content="ok " * 300) -> list:
            return [result(c, content) for c in made] or [{"type": "text", "text": "go on"}]

        made = turn({"type": "text", "text": "Where is item 3? Then call shell once."})
        assert sent > 4096, "too short to be cached"
        turn(*answer(made))
        made = turn({"type": "text", "text": "Call shell 12 times at once, in one reply."})
        turn(*answer(made))
        image = {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": PNG},
        }
        made = turn({"type": "text", "text": "Call shell once."}, image)
        turn(*answer(made), {"type": "text", "text": "Then say done."})
        made = turn({"type": "text", "text": "Call shell once."})
        turn(*answer(made, ""))
        turn({"type": "text", "text": "Where is item 5?"})
    finally:
        proxy.stop()
        shutil.rmtree(tmp_path / "state", ignore_errors=True)  # it has your address
