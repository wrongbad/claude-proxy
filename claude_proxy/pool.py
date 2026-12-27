"""Live claude processes, kept for the conversations they hold.

A request that goes on from what one has heard, with one message more, is given to
it; so its prompt cache holds. Any other gets a new one, told the whole of it.

There are at most `size`, busy and idle together, started as they are needed. To
start one past that, the idle one least recently used is stopped; with all busy, a
request waits its turn.
"""

import asyncio
from contextlib import asynccontextmanager

from .account import Account
from .claude import Claude
from .messages import canonical


def told_as_it_is(message: dict) -> bool:
    """Whether a claude that waits for results would pass this on unchanged. Anything
    said beside them it takes as said while it worked, and tells the model so, in
    words of its own; an empty result it fills in. A new one, told the whole
    conversation, does neither, and finds the same prompt cache."""
    results = [b for b in message["content"] if b["type"] == "tool_result"]
    return not results or (
        len(results) == len(message["content"]) and all(b["content"] for b in results)
    )


class Lease:
    """A claude, for one request. Kept, if keep() is called; else stopped."""

    def __init__(self, pool):
        self.pool = pool
        self.claude: Claude | None = None
        self.kept = False

    def keep(self) -> None:
        self.kept = True
        self.pool.idle.append(self.claude)
        self.pool.release()


class Pool:
    def __init__(self, size: int):
        self.account = Account()
        self.size = size
        self.idle: list[Claude] = []  # the least recently used first
        self.busy = 0
        self.started: set[Claude] = set()  # those that may still run
        self.slots = asyncio.Semaphore(size)  # one for each request being served

    def release(self) -> None:
        self.busy -= 1
        self.slots.release()

    def take(self, setup: dict, messages: list) -> Claude | None:
        before = canonical(messages[:-1])
        for n in reversed(range(len(self.idle))):
            claude = self.idle[n]
            if not claude.alive:
                del self.idle[n]
                claude.stop()
            elif claude.setup == setup and claude.held == before:
                del self.idle[n]
                if told_as_it_is(messages[-1]):
                    return claude
                claude.stop()  # the conversation goes on in a new one
                return None
        return None

    @asynccontextmanager
    async def lease(self, setup: dict, messages: list):
        await self.slots.acquire()
        self.busy += 1
        lease = Lease(self)
        try:
            lease.claude = self.take(setup, messages)
            if not lease.claude:
                while self.busy + len(self.idle) > self.size:  # busy counts this one
                    self.idle.pop(0).stop()
                self.started = {c for c in self.started if c.alive}
                lease.claude = Claude(setup, self.account.config)
                await lease.claude.start()
                self.started.add(lease.claude)
            yield lease
        finally:
            if not lease.kept:
                if lease.claude:
                    lease.claude.stop()
                self.release()

    async def close(self) -> None:
        """Stops them all, once no request is being served."""
        self.idle.clear()
        running = [c for c in self.started if c.alive]
        for claude in running:
            claude.stop()
        await asyncio.gather(*(c.process.wait() for c in self.started))
