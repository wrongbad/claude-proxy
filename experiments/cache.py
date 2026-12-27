"""Does a new claude for each request find the conversation's prompt cache?

    uv run experiments/cache.py [--model claude-haiku-4-5] [--turns 5]
    uv run experiments/cache.py --agent --model claude-opus-5-6 [--turns 6]

One conversation, continued four ways, each with claude as it comes and with the
proxy's settings. Prints what every turn read from the cache and wrote to it.
Spends a little of your subscription: 40 requests of some 10k tokens.

--agent is the harder case, a client's tool and thinking, the way the proxy does it
(replay, with its settings).

    flatten   a new claude -p per turn, the transcript pasted into one prompt
    resume    a new claude -p --resume per turn, told only the new message
    replay    a new claude per turn, told the history message by message
    warm      one claude for the whole conversation, to compare: not what the proxy does
"""

import argparse
import asyncio
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from claude_proxy import claude as cli
from claude_proxy.account import Account

# As it comes: nothing of the proxy's, but no tools or settings of its own.
PLAIN_ARGS = ["-p", "--input-format", "stream-json", "--output-format", "stream-json"]
PLAIN_ARGS += ["--verbose", "--include-partial-messages", "--no-session-persistence"]
PLAIN_ARGS += ["--tools", "", "--setting-sources", ""]
PLAIN_ARGS += ["--strict-mcp-config"]  # or your claude.ai connectors join at turn 2
PROXY_ARGS, PROXY_ENV = cli.ARGS, cli.ENV


def facts(start: int, count: int) -> str:
    return "".join(f"Item {n} is in bin {n * 7 % 101}.\n" for n in range(start, start + count))


def question(turn: int) -> str:
    return f"{facts(1000 * turn, 120)}In which bin is item {1000 * turn + 3}?"


def blocks(text: str) -> list:
    return [{"type": "text", "text": text}]


def next_message(history: list, turn: int, agent: bool) -> dict:
    """What the client says next: results, if it was asked for any, else a question."""
    calls = [b for b in history[-1]["content"] if b["type"] == "tool_use"] if history else []
    if calls:
        content = [
            {"type": "tool_result", "tool_use_id": c["id"], "content": blocks(facts(5000, 80))}
            for c in calls
        ]
    elif agent:
        items = ", ".join(str(1000 * turn + n) for n in (3, 17, 31, 57, 88))
        sums = f"Think it through: multiply together the bins of items {items}, modulo 97."
        content = blocks(f"{facts(1000 * turn, 120)}{sums} Then run `echo N` with the result.")
    else:
        content = blocks(question(turn))
    return {"role": "user", "content": content}


SHELL = {
    "name": "shell",
    "description": "Runs a command.",
    "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}},
}


def setup(model: str, agent: bool = False) -> dict:
    """A conversation of its own: no other shares its cache."""
    system = f"Run {uuid.uuid4()}. Answer in one short sentence.\n{facts(0, 400)}"
    return {
        "model": model,
        "max_tokens": 2000,
        "system": system,
        "tools": [SHELL] if agent else [],
        "extra": {"thinking": {"type": "adaptive"}} if agent else {},
        "betas": "",
    }


class Config:
    """The settings of one of the two sides, and a config directory for it."""

    def __init__(self, proxy: bool, account: Account, root: Path):
        self.proxy = proxy
        root.mkdir()
        (root / "cwd").mkdir()
        self.cwd = root / "cwd"  # the same one for every turn
        if proxy:
            self.env = account.config(root)
        else:
            (root / "config").mkdir()
            self.env = account.places(root / "config")

    async def claude_p(self, setup: dict, prompt: str, *args: str) -> dict:
        """One run of claude -p, the way a script would. Its usage is that of the first
        request: a claude that goes on by itself would add up others."""
        (self.cwd.parent / "system").write_text(setup["system"])
        base = [a for a in (PROXY_ARGS if self.proxy else PLAIN_ARGS)]
        base = base[base.index("--tools") :]
        if self.proxy:
            env = cli.environment(setup)
        else:
            env = {k: v for k, v in cli.environment(setup).items() if k not in PROXY_ENV}
        process = await asyncio.create_subprocess_exec(
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            *base,
            "--model",
            setup["model"],
            "--system-prompt-file",
            str(self.cwd.parent / "system"),
            *args,
            env=env | self.env,
            cwd=self.cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        out, _ = await process.communicate(prompt.encode())
        lines = [json.loads(line) for line in out.splitlines()]
        result = lines[-1]
        assert not result["is_error"], result["result"]
        first = next(line for line in lines if line["type"] == "assistant")
        return result | {"usage": first["message"]["usage"]}


async def flatten(config: Config, setup: dict, turns: int):
    transcript = ""
    for turn in range(1, turns + 1):
        transcript += f"User: {question(turn)}\n"
        result = await config.claude_p(setup, transcript, "--no-session-persistence")
        transcript += f"Assistant: {result['result']}\n"
        yield result["usage"]


async def resume(config: Config, setup: dict, turns: int):
    session = []
    for turn in range(1, turns + 1):
        result = await config.claude_p(setup, question(turn), *session)
        session = ["--resume", result["session_id"]]
        yield result["usage"]


async def say_more(claude: cli.Claude, content: list) -> None:
    """Another turn of a claude that is still running, which the proxy never does."""
    claude.reply = cli.Reply()
    claude.say(content)
    async for line in claude.lines():
        if line["type"] == "stream_event" and line["event"]["type"] not in ("ping", "message_stop"):
            claude.reply.add(line["event"])
        elif line["type"] == "result" and claude.reply.message:  # not the turn before's
            return


async def stream_json(config: Config, setup: dict, turns: int, keep: bool):
    """With the proxy's own code, which tells a new claude the history."""
    history, claude = [], None
    try:
        for turn in range(1, turns + 1):
            history.append(next_message(history, turn, bool(setup["tools"])))
            if claude and keep:
                await say_more(claude, history[-1]["content"])
            else:
                if claude:
                    await claude.stop()
                claude = cli.Claude(setup, lambda dir: config.env)
                await claude.start()
                async for _ in claude.turn(history):
                    pass
            message = claude.reply.message
            history.append({"role": "assistant", "content": message["content"]})
            yield message["usage"] | {"blocks": [b["type"] for b in message["content"]]}
    finally:
        if claude:
            await claude.stop()


WAYS = {
    "flatten": flatten,
    "resume": resume,
    "replay": lambda *a: stream_json(*a, keep=False),
    "warm": lambda *a: stream_json(*a, keep=True),
}


async def measure(name, config, model, turns, agent=False) -> list:
    return [u async for u in WAYS[name](config, setup(model, agent), turns)]


def table(title: str, rows: dict) -> None:
    print(f"\n{title}: tokens read from cache / written to it, by turn")
    for name, turns in rows.items():
        sent = [
            (
                u["cache_read_input_tokens"] or 0,
                u["input_tokens"] + (u["cache_creation_input_tokens"] or 0),
            )
            for u in turns
        ]
        cells = "".join(f"{read:>8} /{paid:>6}" for read, paid in sent)
        # of all that had been sent before the last turn, the part it did not pay for again
        reused = min(sent[-1][0] / sum(sent[-2]), 1)
        print(f"  {name:8}{cells}   reused {reused:4.0%}")
        if blocks := [b for u in turns for b in u.get("blocks", [])]:
            calls, thoughts = blocks.count("tool_use"), blocks.count("thinking")
            if calls:
                print(f"          {calls} tool calls, {thoughts} thinking blocks, all sent back")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="claude-haiku-4-5")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--agent", action="store_true", help="tool calls and thinking")
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="claude-proxy-experiment-"))
    try:
        account = Account()
        account.template = root / "template"
        await account.prepare()
        sides = [(False, "claude as it comes"), (True, "with the proxy's settings")]
        ways = ["replay"] if args.agent else list(WAYS)
        for proxy, title in sides[1:] if args.agent else sides:
            cli.ARGS, cli.ENV = (PROXY_ARGS, PROXY_ENV) if proxy else (PLAIN_ARGS, {})
            config = Config(proxy, account, root / ("proxy" if proxy else "plain"))
            if not proxy:  # once, to fetch your profile, as yours long since has
                await config.claude_p(setup(args.model), "hi", "--no-session-persistence")
            runs = [measure(name, config, args.model, args.turns, args.agent) for name in ways]
            table(title, dict(zip(ways, await asyncio.gather(*runs))))
    finally:
        shutil.rmtree(root, ignore_errors=True)  # your profile was in it


if __name__ == "__main__":
    asyncio.run(main())
