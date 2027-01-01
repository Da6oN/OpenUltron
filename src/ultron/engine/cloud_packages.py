"""Which Python package each cloud key needs, as ``CloudEngine`` imports them.

``CloudEngine`` skips a provider whose package is missing, so a configured key then
looks like no engine at all. This says which package is missing and how to add it.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CloudPackage:
    keys: tuple[str, ...]  # any of them configures the provider
    module: str  # what CloudEngine imports
    package: str  # its name on PyPI
    extra: str  # the extra in pyproject.toml that brings it

    def configured_key(self, env: Mapping[str, str]) -> str:
        """The name (never the value) of the key that is set, or ""."""
        return next((k for k in self.keys if env.get(k, "").strip()), "")


CLOUD_PACKAGES = (
    CloudPackage(("OPENAI_API_KEY",), "openai", "openai", "inference-cloud"),
    CloudPackage(("ANTHROPIC_API_KEY",), "anthropic", "anthropic", "inference-cloud"),
    CloudPackage(
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "google.genai",
        "google-genai",
        "inference-google",
    ),
    CloudPackage(("OPENROUTER_API_KEY",), "openai", "openai", "inference-cloud"),
    CloudPackage(("ATLASCLOUD_API_KEY",), "openai", "openai", "inference-cloud"),
    CloudPackage(("MINIMAX_API_KEY",), "openai", "openai", "inference-cloud"),
    CloudPackage(("DEEPSEEK_API_KEY",), "openai", "openai", "inference-cloud"),
)


def _importable(module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return True


def missing_packages(env: Mapping[str, str] | None = None) -> list[CloudPackage]:
    """The providers that have a key in *env* but not the package they need."""
    env = os.environ if env is None else env
    return [
        p for p in CLOUD_PACKAGES if p.configured_key(env) and not _importable(p.module)
    ]


def describe_missing(
    missing: Sequence[CloudPackage], env: Mapping[str, str] | None = None
) -> str:
    """One sentence per provider, with key names only."""
    env = os.environ if env is None else env
    return "\n".join(
        f"{p.configured_key(env) or p.keys[0]} is set, but the Python package it "
        f"needs ({p.package}) is not installed."
        for p in missing
    )


def install_command(missing: Sequence[CloudPackage]) -> str:
    """The command that adds the packages. --inexact matters: without it uv removes
    every extra that isn't named again, the server's own included."""
    extras = dict.fromkeys(p.extra for p in missing)
    return "uv sync --inexact " + " ".join(f"--extra {e}" for e in extras)
