from __future__ import annotations

import os


def sanitize_proxy_env_for_hf() -> None:
    """Avoid httpx URLPattern failures from macOS IPv6 no_proxy entries.

    The local shell has entries such as ``::1`` and ``::1/128`` in NO_PROXY.
    Some huggingface_hub/httpx versions parse those as URL patterns and raise
    ``Invalid port: ':1'`` before any request is made. Clearing only NO_PROXY is
    enough for local HF cache/download operations and keeps real proxy vars
    untouched.
    """

    for key in ("NO_PROXY", "no_proxy"):
        value = os.environ.get(key, "")
        if "::" in value:
            os.environ.pop(key, None)
