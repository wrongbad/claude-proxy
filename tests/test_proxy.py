import itertools
import json
import threading

import anthropic
import httpx
import pytest
from conftest import alive, calls, result, said, text, until, user

TOOL = {"name": "shell", "description": "runs", "input_schema": {"type": "object"}}


def test_chat(proxy):
    with proxy.client.messages.stream(
        model="test-model", max_tokens=100, messages=[user("hi")]
    ) as s:
        pieces = list(s.text_stream)
        message = s.get_final_message()
    assert "".join(pieces) == "heard: hi" and len(pieces) == 2
    assert message.stop_reason == "end_turn" and message.usage.input_tokens


def test_without_streaming(proxy):
    message = proxy.ask('think\ncall shell {"a": [1, "two"]}', stream=False, tools=[TOOL])
    thinking, use = message.content
    assert (thinking.thinking, thinking.signature) == ("hmm", "sig")
    assert use.name == "shell" and use.input == {"a": [1, "two"]}
    assert message.stop_reason == "tool_use"


def test_each_request_gets_a_claude_of_its_own(proxy):
    history = [user("think\none")]
    for word in "two", "three":
        history += [said(proxy.ask(history)), user(word)]
    assert text(proxy.ask(history)) == "heard: three"
    assert len(proxy.starts) == 3
    until(lambda: not any(alive(run["pid"]) for run in proxy.starts), why="one still runs")
    assert [m["role"] for m in proxy.heard] == ["user", "assistant"] * 2 + ["user"]
    thought = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
    assert proxy.heard[1]["content"][0] == thought


def test_every_request_begins_as_the_one_before(proxy):
    """What the prompt cache is found by. Marks for the cache may move, and the same
    thing may be written another way: claude is told it the same."""
    mark = {"cache_control": {"type": "ephemeral"}}
    first = "think\ncall shell\ncall shell"
    history = [user({"type": "text", "text": first, **mark})]

    def turn(*answer):
        """One request, and what the client says to its reply."""
        message = proxy.ask(history, tools=[TOOL])
        history.extend([said(message), user(*answer)])
        return message

    message = proxy.ask(history, tools=[TOOL])
    one, two = calls(message)
    history[0] = user(first)
    history += [said(message), user(result(one, "a"), result(two, "b", **mark))]
    turn({"type": "text", "text": "call shell", **mark})
    message = proxy.ask(history, tools=[TOOL])
    beside = {"type": "text", "text": "and this"}
    history += [said(message), user(result(calls(message)[0]), beside)]
    turn("call shell")
    message = proxy.ask(history, tools=[TOOL])
    history += [said(message), user(result(calls(message)[0], ""))]
    turn("last")
    proxy.ask(history, tools=[TOOL])

    told = [request["messages"] for request in proxy.entries("request")]
    assert len(told) == 7
    for before, after in itertools.pairwise(told):
        assert after[: len(before)] == before


def test_calls(proxy):
    history = [user('call shell {"n": 1}\ncall shell {"n": 2}')]
    message = proxy.ask(history, tools=[TOOL])
    one, two = calls(message)
    png = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    image = {"type": "image", "source": png}
    history += [
        said(message),
        user(result(two, "second", is_error=True), result(one, [image])),
    ]
    assert text(proxy.ask(history, tools=[TOOL])) == "results: second | image"
    got = {r["tool_use_id"]: r for r in proxy.heard[-1]["content"]}
    assert got[one.id]["content"] == [image]
    assert got[two.id]["is_error"]
    assert [t["name"] for t in proxy.entries("tools")[0]["tools"]] == ["shell"]


def test_settings_reach_claude(start):
    proxy = start(ANTHROPIC_API_KEY="sk-mine", ANTHROPIC_BASE_URL="http://elsewhere")
    proxy.ask(
        "hi",
        system=[{"type": "text", "text": "A" * 200_000}, {"type": "text", "text": "B"}],
        max_tokens=1234,
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
        extra_body={"fallbacks": "default"},
        extra_headers={"anthropic-beta": "one,two"},
    )
    [run] = proxy.starts
    assert run["system"] == "A" * 200_000 + "\n\nB"
    env = run["env"]
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "1234"
    assert env["ANTHROPIC_BETAS"] == "one,two"
    assert env["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1", "@file would read this machine's"
    assert json.loads(env["CLAUDE_CODE_EXTRA_BODY"]) == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
        "fallbacks": "default",
    }
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_BASE_URL" not in env


@pytest.mark.parametrize("stop", ["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn"])
def test_the_claude_of_a_reply_is_stopped(proxy, stop):
    message = proxy.ask("call shell" if stop == "tool_use" else f"stop {stop}", tools=[TOOL])
    assert message.stop_reason == stop
    until(lambda: not alive(proxy.starts[0]["pid"]))


def test_so_many_at_once_and_a_hang_up_frees_one(start):
    proxy = start("--concurrency", "1")
    body = {"model": "test-model", "max_tokens": 9, "messages": [user("hang")], "stream": True}
    answers = []
    other = threading.Thread(target=lambda: answers.append(text(proxy.ask("next"))))
    with httpx.stream("POST", proxy.url + "/v1/messages", json=body, timeout=10) as response:
        reply = response.iter_raw()  # kept: dropping it would hang up
        next(reply)
        other.start()
        other.join(1)
        assert other.is_alive() and len(proxy.starts) == 1, "it did not wait"
    other.join(10)
    assert answers == ["heard: next"]
    until(lambda: not alive(proxy.starts[0]["pid"]), why="the hung one still runs")


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("status", [400, 429, 529])
def test_errors_keep_their_status(proxy, status, stream):
    with pytest.raises(anthropic.APIStatusError) as e:
        proxy.ask(f"fail {status}", stream=stream)
    assert e.value.status_code == status and "as asked" in str(e.value)


def test_a_claude_that_dies_says_why(proxy):
    with pytest.raises(anthropic.APIStatusError, match="mock: dying") as e:
        proxy.ask("die")
    assert e.value.status_code == 500
    assert text(proxy.ask("still there?")) == "heard: still there?"


@pytest.mark.parametrize(
    "why, body",
    [
        ("temperature", {"temperature": 0.5}),
        ("top_p", {"top_p": 0.5}),
        ("top_k", {"top_k": 5}),
        ("metadata", {"metadata": {"user_id": "x"}}),
        ("stop_sequences", {"stop_sequences": ["x"]}),
        ("tool_choice", {"tool_choice": {"type": "any"}}),
        ("server tools", {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
        ("strict", {"tools": [TOOL | {"strict": True}]}),
        ("max_tokens", {"max_tokens": 0}),
        ("prefill", {"messages": [user("a"), {"role": "assistant", "content": "b"}]}),
        ("role", {"messages": [{"role": "system", "content": "a"}, user("b")]}),
        (
            "answer the calls",
            {
                "messages": [
                    user("a"),
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "t", "name": "shell", "input": {}}],
                    },
                    user("no result"),
                ]
            },
        ),
    ],
)
def test_what_can_not_be_done_is_refused(proxy, why, body):
    body = {"model": "test-model", "max_tokens": 9, "messages": [user("hi")]} | body
    response = httpx.post(proxy.url + "/v1/messages", json=body)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert why in response.json()["error"]["message"]
    assert not proxy.starts


def test_not_for_web_pages(proxy):
    body = {"model": "test-model", "max_tokens": 9, "messages": [user("hi")]}
    url = proxy.url + "/v1/messages"
    assert httpx.post(url, content=json.dumps(body)).status_code == 403
    assert httpx.post(url, json=body, headers={"Origin": "http://page"}).status_code == 403
    assert not proxy.starts


def test_model_limit(start):
    proxy = start(MOCK_LIMIT="1234")
    with pytest.raises(anthropic.NotFoundError):
        proxy.client.models.retrieve("test-model")
    proxy.ask("hi")
    assert proxy.client.models.retrieve("test-model").max_input_tokens == 1234


def test_your_email_is_not_told(start, tmp_path):
    """Signed in by a file, claude is given a profile with the address blank, and
    told not to fetch it; it signs in from where it did."""
    (tmp_path / "claude").mkdir()
    (tmp_path / "claude" / ".credentials.json").write_text("{}")
    proxy = start()
    proxy.ask("hi")
    warm, run = proxy.starts
    assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" not in warm["env"], "it must fetch one"
    assert run["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert run["env"]["CLAUDE_SECURESTORAGE_CONFIG_DIR"] == str(tmp_path / "claude")
    assert run["profile"] == {
        "userID": "id-1",
        "oauthAccount": {"emailAddress": "", "accountUuid": "u-1"},
    }


def test_nothing_is_left_behind(start, tmp_path):
    """Each claude has a directory of its own, which goes when it does, also if the
    proxy ends while one is still ending."""
    (tmp_path / "claude").mkdir()
    (tmp_path / "claude" / ".credentials.json").write_text("{}")
    proxy = start()
    proxy.ask("done")
    proxy.ask("stop max_tokens")
    until(lambda: not list(tmp_path.glob("claude-proxy-*")), why="those that ended left some")
    proxy.ask("done, and the proxy with it")
    proxy.stop()
    assert not any(alive(run["pid"]) for run in proxy.starts)
    assert not list(tmp_path.glob("claude-proxy-*"))
