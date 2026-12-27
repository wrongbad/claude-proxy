"""One claude process, which holds one conversation.

claude is a program for people, not an API, but it is the way to use Claude on a
subscription. It finds a conversation's prompt cache only from its own last
request, so a new claude for each request would pay for the whole conversation
again each time. So one is kept from turn to turn (pool.py), and all that is odd
about driving it stays in here:

    start   runs it, in its JSON mode, with none of its own tools or context
    lines   reads what it says, and answers what it asks over MCP
    turn    tells it what is new, and yields the API's events for its reply

The client's tools are an MCP server that this module plays on claude's stdin and
stdout: when the model calls one, the turn ends with the calls, and claude waits;
the results, in the next request, answer them.
"""

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

from .messages import canonical, essence

ARGS = [
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--include-partial-messages",
    "--no-session-persistence",
    "--tools",
    "",
    "--strict-mcp-config",
    "--setting-sources",
    "",
    "--disable-slash-commands",
    "--permission-mode",
    "dontAsk",
    "--allowedTools",
    "mcp__proxy",  # the client's tools, all of them: it is the client that runs them
    "--settings",
    '{"attribution":{"commit":"","pr":""}}',  # else it tells the model how to sign commits
    "--mcp-config",
    '{"mcpServers":{"proxy":{"type":"sdk","name":"proxy"}}}',
]

# What claude would add to a request, or change in it, of its own accord: all off.
ENV = {
    "CLAUDE_AGENT_SDK_MCP_NO_PREFIX": "1",  # tools keep the client's names
    "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
    # nothing put in beside what the client says: no file named with @ is read from this
    # machine, and no count of tokens left is told
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_CURRENT_DATE": "1",
    "CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO": "1",
    "CLAUDE_CODE_DISABLE_LEGACY_MODEL_REMAP": "1",  # no other model than the one asked for
    "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
    "CLAUDE_CODE_DISABLE_REFUSAL_RETRY": "1",
    "CLAUDE_CODE_DISABLE_THINKING": "1",  # the client's own, or none, goes in EXTRA_BODY
    "CLAUDE_CODE_EFFORT_LEVEL": "unset",  # likewise
    "CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": "1000000000",
    "CLAUDE_CODE_NO_MODEL_FALLBACK": "1",
    "DISABLE_COMPACT": "1",
    "ENABLE_TOOL_SEARCH": "false",  # every tool is sent, none put off
    "MAX_MCP_OUTPUT_TOKENS": "1000000000",
    "MCP_TOOL_TIMEOUT": "2147483647",
}
# Of its variables that we may have: the rest may be those of a Claude Code we run in.
KEPT = (
    "CLAUDE_CONFIG_DIR",
    "CLAUDE_SECURESTORAGE_CONFIG_DIR",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
# Meant for the clients of this proxy, not for claude: with these it would use an API
# key instead of the subscription, or ask this proxy.
DROPPED = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_BETAS",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_MODEL",
    "MAX_THINKING_TOKENS",
)


class Failed(Exception):
    """A turn that failed, as the API would say it."""

    def __init__(self, message: str, status: int = 500, type: str = "api_error"):
        super().__init__(message)
        self.status, self.type = status, type


def environment(setup: dict) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if (not k.startswith("CLAUDE") or k in KEPT) and k not in DROPPED
    }
    env |= ENV
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(setup["max_tokens"])
    if setup["betas"]:
        env["ANTHROPIC_BETAS"] = setup["betas"]
    if setup["extra"]:  # merged into each request claude makes
        env["CLAUDE_CODE_EXTRA_BODY"] = json.dumps(setup["extra"])
    return env


def mcp(block: dict) -> dict:
    """A result's block, in MCP's terms."""
    if block["type"] == "text":
        return {"type": "text", "text": block["text"]}
    return {
        "type": "image",
        "data": block["source"]["data"],
        "mimeType": block["source"]["media_type"],
    }


class Reply:
    """The message that the events of a stream add up to."""

    def __init__(self):
        self.message: dict | None = None
        self.partial: dict[int, str] = {}  # by index: a tool's input, as JSON so far

    def add(self, event: dict) -> None:
        match event["type"]:
            case "message_start":
                self.message = {**event["message"], "content": []}
            case "content_block_start":
                self.message["content"].append(dict(event["content_block"]))
            case "content_block_delta":
                block, delta = self.message["content"][event["index"]], event["delta"]
                match delta["type"]:
                    case "text_delta":
                        block["text"] += delta["text"]
                    case "thinking_delta":
                        block["thinking"] += delta["thinking"]
                    case "signature_delta":
                        block["signature"] = delta["signature"]
                    case "input_json_delta":
                        index = event["index"]
                        self.partial[index] = self.partial.get(index, "") + delta["partial_json"]
                    case "citations_delta":
                        block["citations"] = [*(block.get("citations") or []), delta["citation"]]
            case "content_block_stop":
                if json_text := self.partial.pop(event["index"], ""):
                    try:
                        self.message["content"][event["index"]]["input"] = json.loads(json_text)
                    except ValueError:  # cut short, by max_tokens
                        pass
            case "message_delta":
                self.message |= event["delta"]
                self.message["usage"] = self.message["usage"] | event["usage"]


def failure(result: dict) -> Failed:
    """From its result line, when its turn failed."""
    why = (
        result.get("result") or "; ".join(result.get("errors") or []) or "it ended without a reply"
    )
    status = result.get("api_error_status")
    if not isinstance(status, int):
        status = 429 if "limit" in why.lower() and "reset" in why.lower() else 500
    kinds = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        529: "overloaded_error",
    }
    return Failed(f"claude: {why}", status, kinds.get(status, "api_error"))


class Claude:
    def __init__(self, setup: dict, config=lambda dir: {}):
        self.setup = setup  # what it is started with, and keeps
        self.config = config  # given its directory, the variables that say where its config is
        self.held: list[dict] | None = None  # the conversation, as it has it; None if new
        self.reusable = False  # whether its last turn left it able to go on
        self.reply: Reply | None = None
        self.limit = None  # the tokens its context holds, once it has said
        # By tool_use id: its request for each call that has no result yet, and the
        # results it has not asked for yet. Which of the two comes first varies.
        self.asked: dict[str, dict] = {}
        self.results: dict[str, dict] = {}
        self.process = None
        self.dir = None
        self.stopping: asyncio.Task | None = None

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(self) -> None:
        # an empty directory: there is no project here for it to tell the model of
        self.dir = Path(tempfile.mkdtemp(prefix="claude-proxy-"))
        (self.dir / "cwd").mkdir()
        (self.dir / "system").write_text(self.setup["system"])
        args = [
            *ARGS,
            "--system-prompt-file",
            str(self.dir / "system"),
            "--model",
            self.setup["model"],
        ]
        with (self.dir / "stderr").open("wb") as errors:
            self.process = await asyncio.create_subprocess_exec(
                "claude",
                *args,
                env=environment(self.setup) | self.config(self.dir),
                cwd=self.dir / "cwd",
                limit=1 << 30,  # a line holds a whole message
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=errors,
            )
        self.write(
            type="control_request",
            request_id="initialize",
            request={"subtype": "initialize", "sdkMcpServers": ["proxy"]},
        )
        self.write(
            type="control_request",
            request_id="limit",
            request={"subtype": "get_context_usage", "detail": "summary"},
        )

    def stop(self) -> asyncio.Task:
        """Has it end. The task is done when it has, and its directory is gone."""
        if not self.stopping:
            self.stopping = asyncio.create_task(self.end())
        return self.stopping

    async def end(self) -> None:
        if self.alive:
            self.process.terminate()
        if self.process:
            try:
                async with asyncio.timeout(5):
                    await self.process.wait()
            except TimeoutError:
                self.process.kill()
                await self.process.wait()
        if self.dir:  # only now: it writes there as it ends
            shutil.rmtree(self.dir, ignore_errors=True)

    def say(self, content: list, **line) -> None:
        """A user's message to it, as it is: one that begins with / is not a command."""
        message = {"role": "user", "content": content}
        self.write(type="user", message=message, client_composed=True, **line)

    def write(self, **line) -> None:
        self.process.stdin.write(json.dumps(line).encode() + b"\n")

    def respond(self, line: dict, result: dict) -> None:
        """Answers an MCP request of its."""
        self.write(
            type="control_response",
            response={
                "subtype": "success",
                "request_id": line["request_id"],
                "response": {
                    "mcp_response": {
                        "jsonrpc": "2.0",
                        "id": line["request"]["message"].get("id", 0),
                        "result": result,
                    }
                },
            },
        )

    def answer(self) -> None:
        """Answers each call that it has asked for and that has a result."""
        for id in self.asked.keys() & self.results.keys():
            result = self.results.pop(id)
            self.respond(
                self.asked.pop(id),
                {
                    "isError": result.get("is_error", False),
                    "content": [mcp(b) for b in result["content"]],
                },
            )

    async def lines(self):
        """What it says; its MCP requests are answered here, but for calls, which wait
        for their results. Those are passed on, as a sign that it waits."""
        while text := await self.process.stdout.readline():
            line = json.loads(text)
            match line:
                case {"type": "control_response", "response": {"response": {"rawMaxTokens": n}}}:
                    self.limit = n
            if line["type"] != "control_request":
                yield line
                continue
            match line["request"].get("message"):
                case {"method": "tools/call", "params": params}:
                    self.asked[params["_meta"]["claudecode/toolUseId"]] = line
                    yield line
                    self.answer()
                case {"method": "tools/list"}:
                    tools = [
                        {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "inputSchema": t["input_schema"],
                        }
                        for t in self.setup["tools"]
                    ]
                    self.respond(line, {"tools": tools})
                case {"method": "initialize", "params": params}:
                    self.respond(
                        line,
                        {
                            "protocolVersion": params["protocolVersion"],
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "proxy", "version": "1"},
                        },
                    )
                case _:
                    self.respond(line, {})
        why = (self.dir / "stderr").read_text(errors="replace").strip()
        raise Failed(f"claude: {why or 'it ended without a reply'}")

    async def replay(self, history: list) -> None:
        """Tells a new one all that was said before, none of which it is to reply to."""
        for message in history:
            if message["role"] == "assistant":
                # without a model named, claude takes it for another's, and drops its thinking
                self.write(type="assistant", message={**message, "model": self.setup["model"]})
                continue
            self.say(message["content"], shouldQuery=False)
            async for line in self.lines():
                if line["type"] == "result":
                    if line.get("is_error"):
                        raise failure(line)
                    break

    async def waits(self) -> bool:
        """After a reply with calls: whether it waits for their results, as it should,
        or has gone on by itself, as it does with a call it will not pass on."""
        if self.asked:
            return True
        async for line in self.lines():
            match line:
                case {"type": "control_request"}:
                    return True
                case {"type": "stream_event", "event": {"type": "message_start"}}:
                    break
                case {"type": "result"}:
                    break
        return False

    async def turn(self, messages: list):
        """Tells it what is new; yields the events of its reply, as they come, all but
        message_stop. Then reply.message is the whole of it, and reusable says whether
        it can go on."""
        self.reusable, self.reply = False, Reply()
        new = messages[-1]["content"]
        if self.held is None:
            await self.replay(messages[:-1])
        if self.held is not None and new[0]["type"] == "tool_result":  # it waits for them
            self.results = {b["tool_use_id"]: b for b in new}
            self.answer()
        else:
            self.say(new)

        stop = None
        async for line in self.lines():
            match line:
                case {"type": "stream_event", "event": event, "parent_tool_use_id": None}:
                    if event["type"] == "message_start" and self.reply.message:
                        raise Failed("claude: it started its reply over")
                    if event["type"] == "message_stop":
                        if stop != "end_turn":  # it waits for results, or would go on by itself
                            break
                        continue
                    if event["type"] != "ping":
                        self.reply.add(event)
                    if event["type"] == "message_delta":
                        stop = event["delta"].get("stop_reason")
                        if stop not in ("end_turn", "tool_use"):
                            # Left alone it goes on by itself, at your cost: end it now.
                            self.process.kill()
                            yield event
                            break
                    yield event
                case {"type": "result", "is_error": True}:
                    raise failure(line)
                case {"type": "result"}:
                    break
        if not (self.reply.message and stop):
            raise Failed("claude: it ended without a reply")

        content = [b for b in self.reply.message["content"] if essence(b)]
        self.held = canonical([*messages, {"role": "assistant", "content": content}])
        self.reusable = bool(content) and (
            stop == "end_turn" or (stop == "tool_use" and not self.results and await self.waits())
        )
