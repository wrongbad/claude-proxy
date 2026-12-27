"""Keeps your account's email address out of what the model is told.

Under a subscription, claude puts it in front of every conversation, taken from the
profile cached in its config directory; no setting turns that off. So each claude
gets a config directory of its own, holding that profile with the address blank,
and is told not to fetch it again (CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC). It
still signs in from where your claude keeps its sign-in: claude can be told the two
places apart. Nothing here reads or copies a credential.

The profile is one that claude writes itself, when the proxy starts, in a config
directory that is the proxy's own. Your claude config is not read.

This rests on what claude does today. tests/test_real.py checks it.
"""

import asyncio
import json
import logging
import os
from pathlib import Path

from .claude import Claude, Failed

log = logging.getLogger("claude-proxy")


class Account:
    def __init__(self):
        home = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
        self.signin = Path(os.environ.get("CLAUDE_SECURESTORAGE_CONFIG_DIR") or home).expanduser()
        state = Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser()
        self.template = state / "claude-proxy" / "claude"
        self.profile: str | None = None  # the template's .claude.json, once there is one

    def places(self, config: Path) -> dict:
        return {
            "CLAUDE_CONFIG_DIR": str(config),
            "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(self.signin),
        }

    async def prepare(self) -> None:
        """Has claude write its profile; no model is asked anything."""
        # no file: a sign-in kept in a keychain, say, or none
        if not (self.signin / ".credentials.json").is_file():
            log.warning("No sign-in file in %s: your account's email may be told.", self.signin)
            return
        self.template.mkdir(mode=0o700, parents=True, exist_ok=True)
        setup = {
            "model": "haiku",
            "max_tokens": 1,
            "system": "",
            "tools": [],
            "extra": {},
            "betas": "",
        }
        claude = Claude(setup, lambda dir: self.places(self.template))
        try:
            async with asyncio.timeout(30):
                await claude.start()
                async for line in claude.lines():
                    if line["type"] == "control_response" and claude.limit:
                        break
                while not self.read().get("oauthAccount", {}).get("emailAddress"):
                    await asyncio.sleep(0.1)
                claude.process.stdin.close()  # it writes the rest as it ends
                await claude.process.wait()
        except (TimeoutError, Failed) as e:
            log.warning("claude wrote no profile with an email address. %s", e)
        finally:
            claude.stop()
            if claude.process:
                await claude.process.wait()
        if profile := self.read():
            self.profile = json.dumps(profile)

    def read(self) -> dict:
        try:
            return json.loads((self.template / ".claude.json").read_text())
        except (OSError, ValueError):  # not there yet, or half written
            return {}

    def config(self, dir: Path) -> dict:
        """A config directory for one claude, in its own directory."""
        if not self.profile:
            return {}
        profile = json.loads(self.profile)
        seed = {k: profile[k] for k in ("userID", "machineID") if k in profile}  # one device
        if account := profile.get("oauthAccount"):
            seed["oauthAccount"] = {**account, "emailAddress": ""}
        config = dir / "config"
        config.mkdir(mode=0o700)
        (config / ".claude.json").write_text(json.dumps(seed))
        return {**self.places(config), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
