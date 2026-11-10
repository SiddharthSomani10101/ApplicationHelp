import ipaddress
from urllib.parse import urldefrag, urlsplit, urlunsplit


def normalize_portal_url(url: str) -> str | None:
    """Canonicalize public HTTP(S) URLs for visit and duplicate detection."""
    try:
        parsed = urlsplit(urldefrag(url.strip())[0])
        hostname = parsed.hostname
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not hostname
            or parsed.username
            or parsed.password
            or hostname.lower() == "localhost"
            or hostname.lower().endswith((".localhost", ".local", ".internal"))
        ):
            return None

        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            return None

        port = parsed.port
        scheme = parsed.scheme.lower()
        host = hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        netloc = host
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            netloc = f"{netloc}:{port}"

        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/") or "/"
        return urlunsplit((scheme, netloc, path, parsed.query, ""))
    except ValueError:
        return None
