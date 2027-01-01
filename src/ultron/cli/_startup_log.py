"""Write why ``ultron serve`` stopped to server.log, however it was started.

Only ``ultron start`` sends the server's output to server.log. Started any other way
(a terminal that closes, the desktop app, a scheduled task) the reason was lost and
the log stayed empty.
"""

from __future__ import annotations

import functools
import os
import re
import sys
import traceback
from datetime import datetime
from typing import Any, Callable, NoReturn

from rich.console import Console
from rich.text import Text

from ultron.security.credential_stripper import CredentialStripper

_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)


class _ReportedExit(SystemExit):
    """An exit whose reason is already in server.log."""


def _redact(text: str) -> str:
    """Drop every configured secret: no message may carry the value of a key."""
    secrets = {
        value.strip()
        for name, value in os.environ.items()
        if _SECRET_NAME.search(name) and len(value.strip()) >= 8
    }
    for value in sorted(secrets, key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    return CredentialStripper().strip(text)


def log_startup_error(message: str) -> bool:
    """Append *message* to server.log; True when stderr already is that file.

    Never raises: a log that can't be written must not hide the error itself."""
    from ultron.cli import daemon_cmd
    from ultron.security.file_utils import secure_create

    try:
        path = secure_create(daemon_cmd._LOG_FILE)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as log:
            log.write(f"{stamp} ERROR ultron serve: {_redact(message).rstrip()}\n")
            try:
                return os.path.sameopenfile(log.fileno(), sys.stderr.fileno())
            except (AttributeError, OSError, ValueError):  # no real stderr
                return False
    except OSError:
        return False


def fail_startup(console: Console, title: str, help_text: str) -> NoReturn:
    """Say why the server can't start, on screen and in server.log, and exit 1."""
    from ultron.cli import daemon_cmd

    if not log_startup_error(f"{title}\n{help_text}"):
        console.print(Text(title, style="bold red"))
        console.print()
        # Plain text: a command in it must not be read as markup, nor wrapped.
        console.print(Text(help_text), soft_wrap=True)
        console.print(Text(f"\nLog: {daemon_cmd._LOG_FILE}"), soft_wrap=True)
    raise _ReportedExit(1)


def log_unexpected_exit(command: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate the serve command: an error nobody reported goes to server.log too."""

    @functools.wraps(command)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return command(*args, **kwargs)
        except _ReportedExit:
            raise
        except SystemExit as exc:
            if exc.code not in (None, 0):
                # Uvicorn exits like this when its port is taken: the OSError is
                # what the SystemExit was raised from.
                cause = f": {exc.__context__}" if exc.__context__ else ""
                log_startup_error(f"Stopped with exit code {exc.code}{cause}")
            raise
        except Exception:
            log_startup_error(f"Stopped by an error\n{traceback.format_exc()}")
            raise

    return wrapper
