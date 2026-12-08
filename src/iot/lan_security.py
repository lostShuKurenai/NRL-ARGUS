"""Optional LAN IP discovery, HMAC session auth, TLS helper, and QR pairing helper for ARGUS Care."""

import hmac
import hashlib
from pathlib import Path
import secrets
import socket
import ssl
from typing import Optional


def discover_local_lan_ip() -> str:
    """Discover primary LAN IPv4 address without sending network traffic; fallback 127.0.0.1."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = str(sock.getsockname()[0])
        return ip or "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


class LANSafetyAuth:
    """Constant-time token & HMAC-signed session cookie protection for optional LAN mode."""

    COOKIE_NAME = "argus_care_session"

    def __init__(self, auth_token: Optional[str] = None) -> None:
        tok = (auth_token or "").strip()
        self.token: str = tok if tok else secrets.token_urlsafe(16)
        self._hmac_key: bytes = hashlib.sha256(
            f"{self.token}:{secrets.token_hex(16)}".encode("utf-8")
        ).digest()

    def verify_token(self, candidate: Optional[str]) -> bool:
        if not candidate:
            return False
        try:
            return hmac.compare_digest(candidate.strip().encode("utf-8"), self.token.encode("utf-8"))
        except UnicodeError:
            return False

    def create_session_cookie_value(self) -> str:
        nonce = secrets.token_hex(12)
        sig = hmac.new(self._hmac_key, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{nonce}.{sig}"

    def verify_session_cookie(self, cookie_header: Optional[str]) -> bool:
        if not cookie_header:
            return False
        for part in cookie_header.split(";"):
            k, _, v = part.strip().partition("=")
            if k == self.COOKIE_NAME and "." in v:
                nonce, _, sig = v.partition(".")
                expected = hmac.new(self._hmac_key, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
                if hmac.compare_digest(sig, expected):
                    return True
        return False

    def is_authorized_request(self, headers: dict) -> bool:
        auth_hdr = headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer ") and self.verify_token(auth_hdr[7:]):
            return True
        tok_hdr = headers.get("X-ARGUS-Token", "")
        if self.verify_token(tok_hdr):
            return True
        return self.verify_session_cookie(headers.get("Cookie"))


def build_optional_ssl_context(cert_path: Optional[Path], key_path: Optional[Path]) -> Optional[ssl.SSLContext]:
    """Load TLS server context when both cert and key are supplied."""
    if cert_path is None and key_path is None:
        return None
    if cert_path is None or key_path is None:
        raise ValueError("Both tls_cert_path and tls_key_path are required for HTTPS.")
    cp, kp = Path(cert_path), Path(key_path)
    if not cp.is_file() or not kp.is_file():
        raise FileNotFoundError(f"TLS cert/key not found: cert={cp}, key={kp}")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cp), keyfile=str(kp))
    return ctx


def format_smartphone_pairing_info(url: str, *, has_tls: bool, lan_enabled: bool) -> str:
    """Format caregiver smartphone URL & optional ASCII QR (never embedding auth tokens)."""
    scheme_warn = (
        "TLS HTTPS active."
        if has_tls
        else (
            "WARNING: Plain HTTP LAN test mode — restrict to an isolated trusted network with synthetic non-sensitive requests ONLY."
            if lan_enabled
            else "Localhost loopback mode."
        )
    )
    lines = [
        f"[ARGUS Care] Smartphone / Caregiver URL (no embedded credentials): {url}",
        f"[ARGUS Care] Transport Notice: {scheme_warn}",
        "[ARGUS Care] Foreground alerts active when page is open; background push notifications are NOT enabled.",
    ]
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        lines.append("[ARGUS Care] QR Code (URL only, enter token separately on phone):")
        for row in qr.get_matrix():
            lines.append("  " + "".join("##" if cell else "  " for cell in row))
    except ImportError:
        lines.append("[ARGUS Care] Optional `qrcode` Python package not installed; open the URL above directly.")
    return "\n".join(lines)
