"""The proxy, run as you would, and asked with Anthropic's client; claude is
mock/claude, which logs what it is told."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import pytest

HERE = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def environment(dir: Path, **env) -> dict[str, str]:
    """Nothing of ours that would steer it, and no sign-in of ours."""
    ours = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "CLAUDE"))}
    (dir / "claude").mkdir(exist_ok=True)
    return ours | {
        "CLAUDE_CONFIG_DIR": str(dir / "claude"),
        "XDG_STATE_HOME": str(dir / "state"),
        "TMPDIR": str(dir),
        "MOCK_LOG": str(dir / "mock.log"),
        **env,
    }


class Proxy:
    def __init__(self, dir: Path, *args: str, path=HERE / "mock", **env):
        self.log = dir / "mock.log"
        env = environment(dir, PYTHONUNBUFFERED="1", **env)
        env["PATH"] = f"{path}:{env['PATH']}"
        while True:  # until it has a port that no other test took first
            port = free_port()
            command = [sys.executable, "-m", "claude_proxy", "--port", str(port), *args]
            self.process = subprocess.Popen(
                command, env=env, cwd=dir, text=True, stdout=subprocess.PIPE
            )
            if any("Running on" in line for line in self.process.stdout):
                break
            assert self.process.wait() and listens(port), "the proxy did not start"
        self.url = f"http://127.0.0.1:{port}"
        self.client = anthropic.Anthropic(
            base_url=self.url, api_key="unused", max_retries=0, timeout=30
        )

    def entries(self, event: str) -> list[dict]:
        if not self.log.exists():
            return []
        entries = map(json.loads, self.log.read_text().splitlines())
        return [e for e in entries if e["event"] == event]

    @property
    def starts(self) -> list[dict]:
        return self.entries("start")

    @property
    def heard(self) -> list:
        """The conversation, as the last request of a claude had it."""
        return self.entries("request")[-1]["messages"]

    def ask(self, messages, stream=True, **kw):
        kw = {"model": "test-model", "max_tokens": 100} | kw
        if isinstance(messages, str):
            messages = [user(messages)]
        if not stream:
            return self.client.messages.create(messages=messages, **kw)
        with self.client.messages.stream(messages=messages, **kw) as s:
            return s.get_final_message()

    def stop(self) -> None:
        self.process.terminate()
        self.process.wait(10)


def user(*content) -> dict:
    return {"role": "user", "content": content[0] if isinstance(content[0], str) else list(content)}


def said(message) -> dict:
    return {"role": "assistant", "content": [b.to_dict() for b in message.content]}


def result(call, content="done", **kw) -> dict:
    return {"type": "tool_result", "tool_use_id": call.id, "content": content, **kw}


def calls(message) -> list:
    return [b for b in message.content if b.type == "tool_use"]


def text(message) -> str:
    return "".join(b.text for b in message.content if b.type == "text")


def listens(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def until(condition, seconds=10.0, why="") -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"not within {seconds}s: {why}"
        time.sleep(0.02)


@pytest.fixture
def start(tmp_path):
    started = []

    def make(*args, **kw) -> Proxy:
        started.append(proxy := Proxy(tmp_path, *args, **kw))
        return proxy

    yield make
    for proxy in started:
        proxy.stop()


@pytest.fixture
def proxy(start):
    return start()
