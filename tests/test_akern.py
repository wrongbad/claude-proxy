"""akern, through its anthropic provider, to the proxy. Set AKERN to run it:

AKERN=path/to/akern uv run pytest tests/test_akern.py
"""

import itertools
import os
import shlex
import subprocess
import threading

import pytest
from conftest import environment, until

AKERN = shlex.split(os.environ.get("AKERN", ""))
pytestmark = pytest.mark.skipif(not AKERN, reason="AKERN, the command to test, is not set")


def test_akern_runs_a_command_and_goes_on(proxy, tmp_path):
    env = environment(
        tmp_path,
        AKERN_PROVIDER="anthropic",
        AKERN_MODEL="test-model",
        AKERN_SHELL="bash",
        ANTHROPIC_BASE_URL=proxy.url,
        ANTHROPIC_API_KEY="unused",
        NO_COLOR="1",
    )
    command = [os.path.abspath(AKERN[0]) if "/" in AKERN[0] else AKERN[0], *AKERN[1:], "session"]
    akern = subprocess.Popen(
        command,
        cwd=tmp_path,
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    screen = []
    threading.Thread(target=lambda: screen.extend(akern.stdout), daemon=True).start()

    def say(line, hear):
        akern.stdin.write(line + "\n")
        akern.stdin.flush()
        until(lambda: hear in "".join(screen), 20, why=f"{hear!r} on screen: {''.join(screen)}")

    try:
        say('call shell {"command": "echo marker-$((6*7))"}', "results: [exit 0]")
        say("and again", "heard: and again")
        akern.stdin.close()
        assert akern.wait(20) == 0
    finally:
        akern.kill()

    told = [request["messages"] for request in proxy.entries("request")]
    assert len(told) == 3
    for before, after in itertools.pairwise(told):
        assert after[: len(before)] == before, "the prompt cache would be missed"
    results = [b for m in proxy.heard for b in m["content"] if b["type"] == "tool_result"]
    assert "marker-42" in results[0]["content"][0]["text"]
