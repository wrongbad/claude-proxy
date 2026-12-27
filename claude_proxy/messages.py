"""The request: what of the Messages API is taken, in one shape; and what makes
two conversations the same one.

What can not be carried out is refused, never dropped: claude is told the rest.
"""

import re

FIELDS = {
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "max_tokens",
    "stream",
    "thinking",
    "output_config",
    "fallbacks",
    "cache_control",  # claude caches the conversation itself
}
TOOL = {"type", "name", "description", "input_schema", "cache_control"}
NAME = re.compile(r"[A-Za-z0-9_-]{1,128}")


class Refused(Exception):
    """An invalid_request_error."""


def check(condition, why: str) -> None:
    if not condition:
        raise Refused(why)


def uncached(block: dict) -> dict:
    """Without the client's cache_control: claude puts its own marks."""
    return {k: v for k, v in block.items() if k != "cache_control"}


def blocks(content, where: str) -> list:
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    check(isinstance(content, list), f"{where}: content must be a string or a list")
    for block in content:
        check(isinstance(block, dict) and "type" in block, f"{where}: a block without a type")
        check(block["type"] != "text" or isinstance(block.get("text"), str), f"{where}: no text")
    return [uncached(b) for b in content if not (b["type"] == "text" and not b["text"])]


def result_block(block: dict, where: str) -> dict:
    content = blocks(block.get("content") or [], where)
    for b in content:
        image = b["type"] == "image" and b.get("source", {}).get("type") == "base64"
        check(
            b["type"] == "text" or image,
            f"{where}: a tool_result may hold only text and base64 images",
        )
    return {**block, "content": content}


def conversation(messages) -> list:
    """Each message with a list of blocks, and no two in a row from the same side."""
    check(isinstance(messages, list) and messages, "messages: at least one is required")
    out: list[dict] = []
    for n, message in enumerate(messages):
        where = f"messages.{n}"
        check(isinstance(message, dict), f"{where}: not an object")
        role = message.get("role")
        check(role in ("user", "assistant"), f"{where}: role must be user or assistant")
        check(not message.keys() - {"role", "content"}, f"{where}: unknown fields")
        content = blocks(message.get("content"), where)
        kinds = (
            {"text", "image", "document", "tool_result"}
            if role == "user"
            else {"text", "thinking", "redacted_thinking", "tool_use"}
        )
        for b in content:
            check(b["type"] in kinds, f"{where}: {b['type']} blocks are not supported")
        content = [result_block(b, where) if b["type"] == "tool_result" else b for b in content]
        if not content:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += content
        else:
            out.append({"role": role, "content": content})
    check(out and out[-1]["role"] == "user", "the last message must be the user's: no prefill")

    calls: set = set()  # each must be answered by the next message, or claude would wait for good
    for n, message in enumerate(out):
        answers = {b.get("tool_use_id") for b in message["content"] if b["type"] == "tool_result"}
        check(answers == calls, f"messages.{n}: tool_result blocks must answer the calls before")
        calls = {b.get("id") for b in message["content"] if b["type"] == "tool_use"}
    return out


def tools(given) -> list:
    check(isinstance(given, list), "tools: must be a list")
    out = []
    for tool in given:
        check(isinstance(tool, dict), "tools: not an object")
        check(tool.get("type") in (None, "custom"), "tools: server tools are not supported")
        if unknown := tool.keys() - TOOL:
            raise Refused(f"tools: {min(unknown)} is not supported")
        name = tool.get("name", "")
        check(NAME.fullmatch(name), f"tools: not a tool name: {name!r}")
        check(isinstance(tool.get("input_schema"), dict), f"tools: {name}: no input_schema")
        out.append(uncached(tool))
    return out


def system(given) -> str:
    if given is None:
        return ""
    content = blocks(given, "system")
    check(all(b["type"] == "text" for b in content), "system: text blocks only")
    return "\n\n".join(b["text"] for b in content)


def parse(body, betas: str) -> tuple[dict, list]:
    """The setup, which a claude is started with and keeps, and the conversation."""
    check(isinstance(body, dict), "the body must be a JSON object")
    if unknown := body.keys() - FIELDS:
        raise Refused(f"{min(unknown)}: not supported by claude-proxy")
    model = body.get("model")
    check(isinstance(model, str) and model and not model.startswith("-"), "model: required")
    max_tokens = body.get("max_tokens")
    check(type(max_tokens) is int and max_tokens > 0, "max_tokens: a positive integer is required")
    check(
        body.get("tool_choice") in (None, {"type": "auto"}),
        "tool_choice: only auto is supported",
    )
    setup = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system(body.get("system")),
        "tools": tools(body.get("tools") or []),
        "extra": {k: body[k] for k in ("thinking", "output_config", "fallbacks") if k in body},
        "betas": betas,
    }
    return setup, conversation(body.get("messages"))


def essence(block: dict):
    """What of a block makes a conversation what it is; None if nothing does. Thinking
    does not: the claude that thought it has it."""
    match block["type"]:
        case "thinking" | "redacted_thinking":
            return None
        case "text":
            return {"type": "text", "text": block["text"]} if block["text"] else None
        case "tool_use":
            return {k: block.get(k) for k in ("type", "id", "name", "input")}
        case "tool_result":
            return {
                "type": "tool_result",
                "tool_use_id": block["tool_use_id"],
                "is_error": bool(block.get("is_error")),
                "content": [essence(b) for b in block["content"]],
            }
    return uncached(block)


def canonical(messages: list) -> list:
    return [
        {"role": m["role"], "content": [c for b in m["content"] if (c := essence(b))]}
        for m in messages
    ]
