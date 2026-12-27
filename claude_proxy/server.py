"""The HTTP side: Anthropic's Messages API, as far as claude can carry it out."""

import json

from aiohttp import web

from .claude import Failed
from .messages import Refused, parse
from .pool import Pool

MAX_BODY = 64 << 20  # bytes: more than the API takes
POOL = web.AppKey("pool", Pool)
LIMITS = web.AppKey("limits", dict)  # by model: the tokens its context holds


def error(status: int, type: str, message: str) -> web.Response:
    body = {"type": "error", "error": {"type": type, "message": message}}
    return web.json_response(body, status=status)


async def send(response: web.StreamResponse, event: dict) -> None:
    await response.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


async def messages(request: web.Request) -> web.StreamResponse:
    # A web page can post to this machine: not without asking first, if it must say
    # that it sends JSON; and it always says where it is from.
    if request.content_type != "application/json" or "Origin" in request.headers:
        return error(403, "permission_error", "not for web pages: send JSON, and no Origin")
    try:
        body = await request.json()
    except ValueError:
        return error(400, "invalid_request_error", "the body is not JSON")
    try:
        betas = ",".join(request.headers.getall("anthropic-beta", []))
        setup, conversation = parse(body, betas)
    except Refused as e:
        return error(400, "invalid_request_error", str(e))
    return await reply(request, setup, conversation, bool(body.get("stream")))


async def reply(request, setup, conversation, stream) -> web.StreamResponse:
    response = None  # begun with the first event: until then a failure has its own status
    try:
        async with request.app[POOL].lease(setup, conversation) as lease:
            claude = lease.claude
            async for event in claude.turn(conversation):
                if not stream:
                    continue
                if response is None:
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await response.prepare(request)
                await send(response, event)
            if claude.limit:
                request.app[LIMITS][setup["model"]] = claude.limit
            message = claude.reply.message
            if claude.reusable:
                lease.keep()  # before the client hears the end, and asks again
    except (Failed, OSError) as e:  # OSError: it could not be started, or has gone
        status, type = (e.status, e.type) if isinstance(e, Failed) else (500, "api_error")
        if response is None:
            return error(status, type, str(e))
        await send(response, {"type": "error", "error": {"type": type, "message": str(e)}})
    else:
        if not stream:
            return web.json_response(message)
        await send(response, {"type": "message_stop"})
    await response.write_eof()
    return response


async def model(request: web.Request) -> web.Response:
    """What is known of one: how much it holds, once a claude has said."""
    id = request.match_info["id"]
    if not (limit := request.app[LIMITS].get(id)):
        return error(404, "not_found_error", f"nothing is known of {id} yet")
    about = {"type": "model", "id": id, "display_name": id, "created_at": "1970-01-01T00:00:00Z"}
    return web.json_response({**about, "max_input_tokens": limit})


async def unknown(request: web.Request) -> web.Response:
    return error(404, "not_found_error", f"claude-proxy has no {request.method} {request.path}")


def app(size: int) -> web.Application:
    app = web.Application(client_max_size=MAX_BODY)
    app[POOL] = Pool(size)
    app[LIMITS] = {}
    app.router.add_post("/v1/messages", messages)
    app.router.add_get("/v1/models/{id}", model)
    app.router.add_route("*", "/{path:.*}", unknown)

    async def prepare(app):
        await app[POOL].account.prepare()

    async def close(app):
        await app[POOL].close()

    app.on_startup.append(prepare)
    app.on_cleanup.append(close)
    return app
