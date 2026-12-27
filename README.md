# claude-proxy

Anthropic's Messages API on localhost, answered by the `claude` CLI, so that your
own agent or script can use a Claude subscription.

The CLI finds a conversation's prompt cache only from its own last request, so a
proxy that runs a new `claude -p` for each request pays for the whole conversation
again each time. This one keeps a pool of live `claude` processes, and hands each
request to the one that already holds its conversation.

For your own use, on your own machine. Anthropic's terms restrict offering
subscription access to others through third-party tools.

## Run it

You need Linux, Python 3.12+, [uv](https://docs.astral.sh/uv/), and
[Claude Code](https://code.claude.com) signed in (`claude auth login`). Tested with
Claude Code 2.1.358.

```sh
git clone https://github.com/wrongbad/claude-proxy && cd claude-proxy
uv run claude-proxy          # [--port 8377] [--pool 32] [--host 127.0.0.1]
```

Point any Anthropic client at it. The API key is not looked at, but clients want one.

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8377", api_key="unused")
with client.messages.stream(
    model="claude-haiku-4-5",  # or an alias of claude's: haiku, sonnet, opus
    max_tokens=1000,
    messages=[{"role": "user", "content": "Hello"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

With [akern](https://github.com/wrongbad/akern-python):

```sh
export AKERN_PROVIDER=anthropic ANTHROPIC_BASE_URL=http://127.0.0.1:8377 ANTHROPIC_API_KEY=unused
```

## The pool

A request is given to a live process if its settings are the same, and its messages
are what that process has heard and replied, plus one more. Settings are `model`,
`system`, `tools`, `max_tokens`, `thinking`, `output_config`, `fallbacks` and the
beta headers. `cache_control`, and writing text as a string or as a block, make no
difference. Thinking blocks are not compared: a live process has its own.

Any other request gets a new process, which is told the whole conversation first.
That covers an edited or branched conversation and a restarted proxy. It also
covers two things a waiting process would not pass on as they are: anything sent
beside tool results, and an empty result. A new process still finds the prompt
cache, as far as the conversation is unchanged, so what it costs is mostly the
time to start.

Processes are started as needed, at most `--pool` at once. Past that, the idle one
least recently used is stopped; with all of them busy, a request waits. An idle one
holds some 25 MB besides the program they share, more with a long conversation.
Hanging up on a request stops its process.

## What the model is told

The aim is to be transparent, so that another harness can bring its own system
prompt and tools and be in charge. `system`, `messages`, the tools' names,
descriptions and schemas, `max_tokens`, `thinking`, `output_config`, `fallbacks`
and `anthropic-beta` (added to claude's own) reach the API as you sent them.

What claude would add of its own accord is turned off: its tools and system prompt,
CLAUDE.md, memory, the date and environment, slash commands, `@file` mentions
(which would read files of the proxy's machine), and its retries and fallbacks to
other models.

What remains:

- Two system blocks come before yours: a billing header, and "You are a Claude
  agent, built on Anthropic's Claude Agent SDK."
- Blocks of `system` are joined into one, with a blank line between.
- Your `cache_control` is accepted and not passed on: claude places its own.
- A `max_tokens` above the model's limit is lowered to it, silently.

### Your email address

Under a subscription, claude tells the model your account's email address, in every
conversation, and has no setting against it. The proxy gives each process a config
directory whose copy of your profile has the address blank, and turns off claude's
nonessential traffic (telemetry and the like) so that it is not fetched again. Your
sign-in stays where it is, and the proxy never reads it.

To make that profile, claude writes one, address and all, under
`~/.local/state/claude-proxy/` when the proxy starts.

This works with a sign-in kept in a file (`~/.claude/.credentials.json`). Otherwise
the proxy warns that the address may be told.

## What is refused

What can not be carried out gets a 400 saying so; nothing is silently dropped.

- `temperature`, `top_p`, `top_k`, `stop_sequences`, `metadata`, and any other
  field not named above, bar `stream` and `cache_control`
- `tool_choice` other than `auto`
- server tools (web search and such), and `strict` or other extras on a tool
- a last message from the assistant (prefill)
- a tool result holding anything but text and base64 images

`/v1/messages` streams or not. `/v1/models/{id}` gives `max_input_tokens` once the
model has been asked something. There is nothing else: no token counting, batches
or files.

Errors keep the API's status codes; a spent usage limit is a 429.

## Safety

There is no authentication: anyone who can reach the port spends your
subscription. It listens on localhost, and turns away what a web page could send
(a request with an `Origin`, or not labeled as JSON).

## Hacking

`claude_proxy/claude.py` drives one process, `pool.py` keeps them, `messages.py`
says what is taken and when two conversations are the same, `server.py` is the HTTP
side, and `account.py` is the email address.

```sh
uv run pytest                                  # against a mock claude
AKERN=path/to/akern uv run pytest              # and with akern as the client
REAL_CLAUDE=1 uv run pytest                    # and the real CLI, on a stand-in API: free
REAL_SUBSCRIPTION=1 uv run pytest              # and a few small Haiku calls, on yours
uv run ruff format && uv run ruff check
```

How the proxy keeps claude from adding to a request depends on what claude does
today. After updating it, run the `REAL_` tests.
