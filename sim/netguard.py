"""Simulation only: refuse to talk to, or listen for, anything but this machine or Compose peers."""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

# Service names in our own docker-compose.yml. An allowlist, because a bare host name like
# "idrac01" may well resolve to real hardware on a company network.
COMPOSE_SERVICES = frozenset({"world", "ops", "proxy"})


class NotLocal(ValueError):
    pass


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_local_url(url: str) -> str:
    """Return the URL if it points at this machine or a Compose service, else raise NotLocal."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or parts.username is not None:
        raise NotLocal(f"Refusing {url!r}: need a plain http(s) URL")
    if not _is_loopback(host) and host not in COMPOSE_SERVICES:
        raise NotLocal(f"Refusing {host!r}: only localhost and Compose services are allowed")
    return url


def require_local_bind(host: str) -> str:
    """Listen on loopback only, except inside our own container, where the network is private."""
    if _is_loopback(host) or (host == "0.0.0.0" and os.environ.get("LYAPUNOV_IN_DOCKER") == "1"):
        return host
    raise NotLocal(f"Refusing to listen on {host!r}")
