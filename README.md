# claude-proxy

Anthropic's Messages API on localhost, answered by the `claude` CLI, so that your
own agent or script can use a Claude subscription.

A conversation through an API is many requests, each with the whole history, and
what keeps that affordable is the prompt cache. The CLI is not an API: whether a
request finds the cache depends on how the history is given to it. This proxy
gives it message by message, with everything claude would add turned off, and keeps
each conversation's `claude` process warm for its next turn. See
[Design](#design) for the measurements behind that.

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

## Design

### The problem

The Messages API is stateless: each request carries the conversation so far. The
`claude` CLI is not: it holds a conversation, and takes the next message. A proxy
has to get from one to the other without losing the prompt cache, which is found
by the request beginning, byte for byte, as an earlier one did.

We continued one conversation in four ways
([`experiments/cache.py`](experiments/cache.py): Haiku, five turns of some 1,500
tokens after a 4,400 token system prompt, Claude Code 2.1.358, on a subscription).
Each cell is tokens read from cache / written to it:

```
claude as it comes
           turn 1        turn 2        turn 3        turn 4        turn 5       reused
  flatten     0 / 6438      0 / 7907   4451 / 4922   4451 / 6388   4451 / 7854    41%
  resume      0 / 6436   6426 / 1568   7984 / 1563   9537 / 1563  11090 / 1563   100%
  replay      0 / 6407   4450 / 3496   6012 / 3479   7556 / 3469   9091 / 3471    82%
  warm        0 / 6405   6395 / 1537   7922 / 1533   9445 / 1533  10968 / 1533   100%

with the proxy's settings
  flatten     0 / 5907   4451 / 2922      0 / 8839   4451 / 5854   4451 / 7320    43%
  resume      0 / 5905   5902 / 1469   7368 / 1469   8834 / 1469  10300 / 1469   100%
  replay      0 / 5905   5902 / 1469   7368 / 1469   8834 / 1469  10300 / 1469   100%
  warm        0 / 5903   5900 / 1469   7366 / 1469   8832 / 1469  10298 / 1469   100%
```

"Reused" is how much of what turn 4 sent, turn 5 read back instead of paying for.

- **flatten**, a new `claude -p` with the transcript pasted into one prompt, reuses
  the system prompt at best, and on some turns not even that. The conversation is
  one block of text that is different every time, so what it costs grows with every
  turn.
- **resume**, `claude -p --resume` told only the new message, reuses everything.
- **replay**, a new claude told the history over `stream-json`, depends on the
  settings. As it comes, claude puts its own notes (environment, model, date) in
  front of the newest message. The next request has them further on, so it matches
  only up to where they were, and the last turn is paid for twice. With them off,
  replay reuses everything.
- **warm**, one process for the whole conversation, reuses everything. It needs
  `--strict-mcp-config`, which the experiment sets on both sides: without it, a
  signed-in claude connects your claude.ai connectors after the first turn, puts
  their tools (some 7,000 tokens) in front of the conversation, and misses the
  cache entirely.

The harder case is an agent: a client's tool, and thinking that has to come back
unchanged. Only replay and warm can carry it. On Opus 5.6 (`--agent`), with the
proxy's settings, both reused everything, over six requests with three tool calls,
their thinking sent back each time.

So **the cache does not need a warm process**. It needs the history given as
messages, and nothing added. What a warm process saves is the time to start one and
tell it the history: on Haiku, 0.57s to the first token against 0.71s to 0.76s for
a new process, at 4 and at 40 messages.

We replay rather than `--resume` because the client's messages are the truth: it
may edit or branch them, any request can be rebuilt from them alone, and no
conversation is saved on disk.

### The warm pool

```mermaid
flowchart TD
    R[request: settings + messages] --> M{idle claude with these settings,<br>holding all but the last message?}
    M -- yes --> S[give it the last message]
    M -- no --> N[start a claude, replay the history,<br>give it the last message]
    S --> T[stream its reply to the client]
    N --> T
    T --> K{stopped for end_turn<br>or tool_use?}
    K -- yes --> P[back in the pool]
    K -- no --> X[end the process]
```

Each process holds one conversation, and the proxy remembers what that is: the
messages it was told and the reply it gave. The next request of the conversation
is those, plus one message, so that is the lookup:

- **Settings** must be equal: `model`, `system`, `tools`, `max_tokens`,
  `thinking`, `output_config`, `fallbacks` and the beta headers. A process gets
  them when it starts, and cannot change them.
- **Messages** are compared by meaning: `cache_control`, and writing text as a
  string or as a block, make no difference. Thinking blocks are not compared, as
  a live process has its own.

**Tool calls** are what keeps a turn open. The client's tools are an MCP server
that the proxy plays on the process's stdin and stdout. When the model calls one,
the client gets `stop_reason: tool_use`, and claude is left waiting for the MCP
reply. The client's next request brings the `tool_result`, which is that reply,
and the same process goes on.

A request that matches nothing, because the conversation was edited or branched,
or the proxy restarted, gets a new process and a replay. So do two things a waiting
process would not pass on as they are: anything sent beside tool results, and an
empty result. Either way the cache is found as far as the conversation is unchanged.

Processes are started as needed, at most `--pool` at once. Past that, the idle one
least recently used is stopped; with all of them busy, a request waits. An idle one
holds some 25 MB besides the program they share, more with a long conversation.
Hanging up on a request stops its process. Any stop but `end_turn` or `tool_use`
ends the process too: left alone, claude would go on by itself after
`max_tokens` or a refusal, at your cost.

## What the model is told

The aim is to be transparent, so that another harness can bring its own system
prompt and tools and be in charge. `system`, `messages`, the tools' names,
descriptions and schemas, `max_tokens`, `thinking`, `output_config`, `fallbacks`
and `anthropic-beta` (added to claude's own) reach the API as you sent them.

What claude would add of its own accord is turned off: its tools and system prompt,
your MCP servers and claude.ai connectors, CLAUDE.md, memory, the date and
environment, slash commands, `@file` mentions (which would read files of the
proxy's machine), and its retries and fallbacks to other models.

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
today. After updating it, run the `REAL_` tests, and `experiments/cache.py` for the
cache.
