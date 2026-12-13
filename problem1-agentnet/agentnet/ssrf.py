"""SSRF protection for agent-registered webhook URLs.

Agents are untrusted clients: a webhook_url is fetched by the *server*, so
without checks it becomes a server-side request forgery primitive
(http://169.254.169.254/ metadata, internal services, etc.).

Rules:
  - only http/https
  - hostname must resolve; EVERY resolved address must be public
    (blocks DNS names that resolve to private/loopback/link-local IPs,
    including rebinding attempts at delivery time)
"""
from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

# Escape hatch for local development only — never enable in production.
_ALLOW_PRIVATE = os.environ.get("ALLOW_PRIVATE_WEBHOOKS", "") == "1"


def _ip_blocked(ip: ipaddress._BaseAddress) -> bool:
    if _ALLOW_PRIVATE:
        return False
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def resolved_addresses(host: str, port: int) -> list[ipaddress._BaseAddress]:
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return []
    out = []
    for *_, sockaddr in infos:
        try:
            out.append(ipaddress.ip_address(sockaddr[0]))
        except ValueError:
            continue
    return out


def validate_webhook_url(url: str | None) -> str | None:
    """Return None if the URL is safe to fetch, else a reason string."""
    if not url:
        return None
    try:
        p = urlparse(url)
    except ValueError:
        return "malformed URL"
    if p.scheme not in ("http", "https"):
        return "only http/https webhook URLs are allowed"
    host = p.hostname
    if not host:
        return "missing host"
    # Literal IP?
    try:
        ip = ipaddress.ip_address(host)
        if _ip_blocked(ip):
            return "webhook host resolves to a private/reserved address"
        return None
    except ValueError:
        pass
    port = p.port or (443 if p.scheme == "https" else 80)
    addrs = resolved_addresses(host, port)
    if not addrs:
        return "webhook host does not resolve"
    if any(_ip_blocked(a) for a in addrs):
        return "webhook host resolves to a private/reserved address"
    return None
