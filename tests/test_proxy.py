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


def test_one_claude_for_a_conversation(proxy):
    history = [user("one")]
    for word in "two", "three":
        history += [said(proxy.ask(history)), user(word)]
    assert text(proxy.ask(history)) == "heard: three"
    assert len(proxy.starts) == 1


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
    assert text(proxy.ask(history, tools=[TOOL])) == "results: image | second"
    assert len(proxy.starts) == 1
    got = {r["tool_use_id"]: r for r in proxy.heard[-1]["content"]}
    assert got[one.id]["content"] == [image]
    assert got[two.id]["is_error"]
    assert [t["name"] for t in proxy.entries("tools")[0]["tools"]] == ["shell"]


def test_reuse_is_by_meaning(proxy):
    """Marks for the cache, and how the same thing is written, do not make another
    conversation."""
    cached = {"type": "ephemeral"}
    history = [user({"type": "text", "text": "call shell", "cache_control": cached})]
    message = proxy.ask(history, tools=[TOOL])
    history = [user("call shell"), said(message), user(result(calls(message)[0], "ok"))]
    message = proxy.ask(history, tools=[TOOL], cache_control=cached)
    [done] = history[-1]["content"]
    done["content"] = [{"type": "text", "text": "ok", "cache_control": cached}]
    history += [said(message), user("more")]
    proxy.ask(history, tools=[TOOL])
    assert len(proxy.starts) == 1


def test_conversations_side_by_side(proxy):
    a, b = [user("a1")], [user("b1")]
    for n in 2, 3:
        a += [said(proxy.ask(a)), user(f"a{n}")]
        b += [said(proxy.ask(b)), user(f"b{n}")]
    assert len(proxy.starts) == 2


def test_an_edited_conversation_is_told_again(proxy):
    history = [user("think\none")]
    history += [said(proxy.ask(history)), user("two")]
    proxy.ask(history)
    history[0] = user("think\nuno")
    message = proxy.ask(history)
    assert text(message) == "heard: two" and len(proxy.starts) == 2
    assert proxy.heard[0]["content"] == [{"type": "text", "text": "think\nuno"}]
    assert proxy.heard[1]["content"][0] == {
        "type": "thinking",
        "thinking": "hmm",
        "signature": "sig",
    }


@pytest.mark.parametrize(
    "other",
    [
        {"model": "another"},
        {"system": "be brief"},
        {"max_tokens": 200},
        {"tools": [TOOL]},
        {"thinking": {"type": "adaptive"}},
        {"output_config": {"effort": "low"}},
        {"extra_headers": {"anthropic-beta": "some-beta"}},
    ],
    ids=lambda other: next(iter(other)),
)
def test_other_settings_other_claude(proxy, other):
    history = [user("one")]
    history += [said(proxy.ask(history)), user("two")]
    proxy.ask(history, **other)
    assert len(proxy.starts) == 2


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


@pytest.mark.parametrize("beside", ["text beside", "an empty result"])
def test_what_a_waiting_claude_would_change_goes_to_a_new_one(proxy, beside):
    history = [user("call shell")]
    message = proxy.ask(history, tools=[TOOL])
    if beside == "text beside":
        answer = user(result(calls(message)[0]), {"type": "text", "text": "and this"})
    else:
        answer = user(result(calls(message)[0], ""))
    history += [said(message), answer]
    proxy.ask(history, tools=[TOOL])
    first, _ = proxy.starts
    assert len(proxy.heard) == 3
    got = proxy.heard[2]["content"]
    if beside == "text beside":
        assert [b["type"] for b in got] == ["tool_result", "text"] and got[1]["text"] == "and this"
    else:
        assert got[0]["content"] == []
    until(lambda: not alive(first["pid"]), why="the one it took over from still runs")


def test_least_recently_used_goes(start):
    proxy = start("--pool", "2")
    a, b = [user("a")], [user("b")]
    a += [said(proxy.ask(a)), user("a2")]
    b += [said(proxy.ask(b)), user("b2")]
    a += [said(proxy.ask(a)), user("a3")]  # b is now the older
    proxy.ask("c")
    first, second, third = (run["pid"] for run in proxy.starts)
    until(lambda: not alive(second), why="b's still runs")
    assert alive(first) and alive(third)
    proxy.ask(a)
    assert len(proxy.starts) == 3


def test_a_full_pool_waits_and_a_hang_up_frees_it(start):
    proxy = start("--pool", "1")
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


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "pause_turn"])
def test_other_stops_end_that_claude(proxy, stop):
    message = proxy.ask(f"stop {stop}")
    assert message.stop_reason == stop
    until(lambda: not alive(proxy.starts[0]["pid"]))


def test_a_claude_that_goes_on_by_itself_is_not_kept(proxy):
    message = proxy.ask("goon shell", tools=[TOOL])
    assert message.stop_reason == "tool_use"
    history = [user("goon shell"), said(message), user(result(calls(message)[0], "late"))]
    assert text(proxy.ask(history, tools=[TOOL])) == "results: late"
    assert len(proxy.starts) == 2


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


def test_claudes_end_with_the_proxy(proxy):
    proxy.ask("hi")
    proxy.stop()
    until(lambda: not alive(proxy.starts[0]["pid"]))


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
    """Each claude has a directory of its own, which goes when it does."""
    (tmp_path / "claude").mkdir()
    (tmp_path / "claude" / ".credentials.json").write_text("{}")
    proxy = start("--pool", "1")
    proxy.ask("evicted by the next")
    proxy.ask("stop max_tokens")
    proxy.ask("there when the proxy ends")
    until(lambda: len(list(tmp_path.glob("claude-proxy-*"))) == 1, why="those that ended left some")
    proxy.stop()
    assert not list(tmp_path.glob("claude-proxy-*"))
