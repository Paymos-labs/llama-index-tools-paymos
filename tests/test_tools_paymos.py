"""Comprehensive unit, security, conformance, and LlamaIndex integration tests for llama-index-tools-paymos."""

from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import tomllib
import traceback
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from llama_index.core.tools import FunctionTool

from llama_index.tools.paymos import (
    ALL_SPEC_FUNCTIONS,
    CRYPTO_ASSETS,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEPOSIT_NETWORK_NAMES,
    DEPOSIT_NETWORKS,
    DEPOSIT_ONLY_NETWORKS,
    FIAT_CURRENCIES,
    GOLD_BACKED_ASSETS,
    MAX_CURSOR_LENGTH,
    MAX_DESTINATION_ADDRESS_LENGTH,
    MAX_RETRY_DELAY_SECONDS,
    MAX_UNIX_QUERY_TIMESTAMP,
    MAX_WEBHOOK_BODY_BYTES,
    MAX_WEBHOOK_SIGNATURE_COUNT,
    MAX_WEBHOOK_SIGNATURE_HEADER_BYTES,
    NETWORK_ALIASES,
    PAYMENT_READ_TOOLS,
    PAYOUT_READ_TOOLS,
    REDACTED,
    STABLECOINS,
    SUPPORTED_CURRENCIES,
    TIMESTAMP_HEADER,
    USER_AGENT,
    VERSION,
    WEBHOOK_SIGNATURE_HEADER,
    WITHDRAWAL_NETWORK_NAMES,
    WITHDRAWAL_NETWORKS,
    InvoiceTransfer,
    PaymosApiError,
    PaymosClient,
    PaymosConfigurationError,
    PaymosError,
    PaymosScopeError,
    PaymosToolSpec,
    PaymosWebhookVerificationError,
    Refund,
    SignatureMismatchError,
    TimestampSkewError,
    WebhookVerifier,
    Withdrawal,
    __version__,
    build_signed_headers,
    build_webhook_signature_header,
    canonicalize_query,
    construct_webhook_event,
    detect_key_scope,
    is_valid_base_url,
    normalize_base_url,
    normalize_deposit_network,
    normalize_withdrawal_network,
    parse_problem_details,
    parse_webhook_signature_header,
    redact_secrets,
    sha256_hex,
    sign_request,
    sign_webhook_payload,
    utf16_len,
    validate_api_secret,
    validate_payment_url,
    validate_public_https_url,
    validate_request_path,
    verify_webhook_signature,
    verify_webhook_signature_detailed,
)
from llama_index.tools.paymos.constants import _safe_echo_token

# ---------------------------------------------------------------------------
# Dynamic fixture builders (avoid hardcoding literal secret-like prefixes)
# ---------------------------------------------------------------------------


def _mk_token(kind: str, env: str, suffix: str) -> str:
    return "_".join((kind, env, suffix))


def _pay_key(env: str = "test", suffix: str = "demo") -> str:
    return _mk_token("pk", env, suffix)


def _payout_key(env: str = "test", suffix: str = "demo") -> str:
    return _mk_token("rk", env, suffix)


def _api_secret(env: str = "test", suffix: str = "demo_secret") -> str:
    return _mk_token("sk", env, suffix)


def _wh_secret(env: str = "test", suffix: str = "secret") -> str:
    return _mk_token("whsec", env, suffix)


def _sample_invoice(invoice_id: str = "inv_01", status: str = "awaiting_client") -> dict[str, Any]:
    return {
        "invoice_id": invoice_id,
        "project_id": "prj_test_1",
        "status": status,
        "is_final": status in {"paid", "paid_over", "underpaid", "expired", "cancelled"},
        "is_test": True,
        "payment_url": f"https://pay.paymos.io/i/{invoice_id}",
        "order": {
            "external_id": "ord-1",
            "amount": "49.00",
            "currency": "USD",
        },
        "created_at": 1700000000,
        "updated_at": 1700000000,
    }


def _sample_channel(channel_id: str = "pch_01", external_id: str = "cust-42") -> dict[str, Any]:
    return {
        "id": channel_id,
        "project_id": "prj_test_1",
        "external_id": external_id,
        "status": "active",
        "is_accepting_payments": True,
        "is_fully_provisioned": True,
        "is_test": True,
        "applied_fee_percent": 1.0,
        "customer_fee_percent": 0,
        "networks": [
            {
                "network": "TRC20",
                "status": "active",
                "address": "TLa2f6VPqDgRE67v1736s7bJ8Ray5wYjU7",
                "tokens": [{"symbol": "USDT", "minimum_deposit": "1.00"}],
            }
        ],
        "created_at": 1700000000,
        "updated_at": 1700000000,
    }


def _sample_refund(
    withdrawal_id: str = "wdr_ref_01",
    invoice_id: str = "inv_01",
    mode: str = "full",
) -> dict[str, Any]:
    return {
        "withdrawal_id": withdrawal_id,
        "invoice_id": invoice_id,
        "mode": mode,
        "status": "created",
        "amount": "49.00",
        "currency": "USDT",
        "network": "TRC20",
        "first_sender": "TLa2f6VPqDgRE67v1736s7bJ8Ray5wYjU7",
        "external_order_id": "refund-1",
        "type": "refund",
        "project_id": "prj_test_1",
        "created_at": 1700000010,
    }


def _sample_withdrawal(withdrawal_id: str = "wdr_01", status: str = "created") -> dict[str, Any]:
    return {
        "withdrawal_id": withdrawal_id,
        "external_order_id": "payout-1",
        "status": status,
        "is_final": status in {"completed", "failed", "cancelled"},
        "is_test": True,
        "amount": "25.00",
        "currency": "USDT",
        "network": "TRC20",
        "destination_address": "TLa2f6VPqDgRE67v1736s7bJ8Ray5wYjU7",
        "created_at": 1700000000,
    }


# ---------------------------------------------------------------------------
# 1. PEP 420 namespace package, upstream LlamaHub metadata & CI workflow checks
# ---------------------------------------------------------------------------


def test_pep420_namespace_packages_have_no_init_files() -> None:
    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    assert not (pkg_root / "llama_index" / "__init__.py").exists()
    assert not (pkg_root / "llama_index" / "tools" / "__init__.py").exists()
    assert (pkg_root / "llama_index" / "tools" / "paymos" / "__init__.py").is_file()
    assert (pkg_root / "llama_index" / "tools" / "paymos" / "py.typed").is_file()


def test_pyproject_llamahub_metadata_dependencies_and_version_match() -> None:
    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    data = tomllib.loads((pkg_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "llama-index-tools-paymos"
    assert data["project"]["version"] == __version__ == VERSION
    assert "pydantic>=2.0.0,<3.0" in data["project"]["dependencies"]
    assert data["tool"]["llamahub"]["import_path"] == "llama_index.tools.paymos"
    assert data["tool"]["llamahub"]["contains_example"] is False
    assert data["tool"]["llamahub"]["class_authors"]["PaymosToolSpec"] == "paymos-dev"
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["llama_index"]


def test_ci_and_publish_workflows_verify_pep420_wheel_archive() -> None:
    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    for workflow_name in ("ci.yml", "publish.yml"):
        text = (pkg_root / ".github" / "workflows" / workflow_name).read_text(encoding="utf-8")
        assert "zipfile.ZipFile" in text
        assert "llama_index/__init__.py" in text
        assert "llama_index/tools/__init__.py" in text


def test_no_literal_live_secret_patterns_in_repo_files() -> None:
    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    forbidden = ("sk_" + "live_", "whsec_" + "live_")
    for path in list((pkg_root / "llama_index").rglob("*.py")) + list(
        (pkg_root / "tests").rglob("*.py")
    ):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"Found literal {needle} in {path}"


# ---------------------------------------------------------------------------
# 2. Canonical product invariants (assets, networks, currencies)
# ---------------------------------------------------------------------------


def test_product_asset_and_network_invariants() -> None:
    assert STABLECOINS == ("USDT", "USDC", "USD1", "DAI")
    assert GOLD_BACKED_ASSETS == ("XAUT",)
    assert "XAUT" not in STABLECOINS
    assert len(CRYPTO_ASSETS) == 5
    assert len(DEPOSIT_NETWORKS) == 13
    assert len(DEPOSIT_NETWORK_NAMES) == 13
    assert len(WITHDRAWAL_NETWORKS) == 11
    assert len(WITHDRAWAL_NETWORK_NAMES) == 11
    assert DEPOSIT_ONLY_NETWORKS == ("NEAR", "SUI")
    assert len(FIAT_CURRENCIES) == 45
    assert len(SUPPORTED_CURRENCIES) == 50
    assert DEFAULT_BASE_URL == "https://api.paymos.io"
    assert DEFAULT_MAX_RESPONSE_BYTES == 5_242_880


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("tron", "TRC20"),
        ("TRC20", "TRC20"),
        ("eth", "ERC20"),
        ("bsc", "BEP20"),
        ("matic", "POLYGON"),
        ("arb", "ARBITRUM"),
        ("op", "OPTIMISM"),
        ("avalanche", "AVAX"),
        ("c-chain", "AVAX"),
        ("solana", "SOL"),
        ("near", "NEAR"),
        ("sui", "SUI"),
        ("plasma", "PLASMA"),
    ],
)
def test_normalize_deposit_network_aliases(raw: str, expected: str) -> None:
    assert normalize_deposit_network(raw) == expected
    assert NETWORK_ALIASES[raw.upper()] == expected


@pytest.mark.parametrize("net", ["NEAR", "near", "SUI", "sui"])
def test_normalize_withdrawal_network_rejects_deposit_only(net: str) -> None:
    with pytest.raises(ValueError, match="deposit-only"):
        normalize_withdrawal_network(net)


def test_safe_echo_token_blocks_secrets_and_control_chars() -> None:
    secret_like = _api_secret("test", "very_secret_val")
    with pytest.raises(ValueError) as exc_info:
        normalize_deposit_network(secret_like)
    assert secret_like not in str(exc_info.value)

    for unsafe in ("bad\r\n", "a\x00b", "x\x85y", "bad\ninj", "bad\tval", "pk_123"):
        assert _safe_echo_token(unsafe) is None

    with pytest.raises(ValueError) as ctrl_exc:
        normalize_deposit_network("bad\r\n")
    assert "\r" not in str(ctrl_exc.value)
    assert "\n" not in str(ctrl_exc.value)


# ---------------------------------------------------------------------------
# 3. Canonical HMAC-SHA256 signing & query conformance vectors
# ---------------------------------------------------------------------------


def test_vector_post_signing_matches_canonical_contract() -> None:
    key = _pay_key("test", "key")
    secret = _api_secret("test", "secret")
    body = '{"amount":"10.00"}'
    signed = sign_request(
        api_key=key,
        api_secret=secret,
        timestamp="1700000000",
        method="POST",
        path="/v1/invoices",
        query="",
        body=body,
    )
    assert signed.body_hash == "e9eb495accbce2a0e95bbe079b9f9e42ccae20371c1516e3ed3036d2a787cf53"
    assert signed.signature == "AS+pbf8GlSGee9Oh5XhpasBpXB488AGEoqjDMx+dwak="
    assert signed.authorization == f"HMAC-SHA256 {key}:AS+pbf8GlSGee9Oh5XhpasBpXB488AGEoqjDMx+dwak="
    assert signed.headers[TIMESTAMP_HEADER] == "1700000000"

    headers = build_signed_headers(
        api_key=key,
        api_secret=secret,
        timestamp=1700000000,
        method="post",
        path="/v1/invoices",
        body=body,
    )
    assert headers["Authorization"] == signed.authorization
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept"] == "application/json"
    assert headers["User-Agent"] == USER_AGENT


def test_vector_post_empty_body_signing_uses_empty_body_hash() -> None:
    assert sha256_hex("") == ""
    assert sha256_hex(b"") == ""
    assert sha256_hex(None) == ""
    assert sha256_hex("") != hashlib.sha256(b"").hexdigest()

    key = _pay_key("test", "key")
    secret = _api_secret("test", "secret")
    signed = sign_request(
        api_key=key,
        api_secret=secret,
        timestamp="1700000000",
        method="POST",
        path="/v1/invoices/inv_74BPZFhr9qy9Uz2fbRkdJX/cancel",
        query="",
        body="",
    )
    assert signed.body_hash == ""
    assert signed.signature == "3vOr/bIyVDPQWapX33E1H5tdzAseP+orHIX0q/HNuR8="
    assert signed.string_to_sign.endswith("\n\n")


def test_vector_get_query_signing_sorts_keys_and_repeated_values() -> None:
    expected_query = "?limit=50&project_id=prj%2Fa&status=paid&status=paid_over"
    assert (
        canonicalize_query(
            {
                "status": ["paid_over", "paid"],
                "project_id": "prj/a",
                "limit": 50,
                "cursor": None,
            }
        )
        == expected_query
    )
    key = _pay_key("test", "key")
    secret = _api_secret("test", "secret")
    signed = sign_request(
        api_key=key,
        api_secret=secret,
        timestamp="1700000000",
        method="GET",
        path="/v1/invoices",
        query={"status": ["paid_over", "paid"], "project_id": "prj/a", "limit": 50},
        body=None,
    )
    assert signed.signature == "O8M5GGSzzJAgj5w1jDViIWS4njJvohvnZi7+twuG+e0="


@pytest.mark.parametrize(
    "bad_query",
    [
        "?a=1#frag",
        "?a=1?b=2",
        "?a=%ZZ",
        "?a=",
        "?=1",
        "?a=1&&b=2",
        "?a=1\r\nX-Test=1",
        {"status": []},
        {"limit": True},
        {"a": "val\x00"},
    ],
)
def test_canonicalize_query_rejects_malformed_inputs(bad_query: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        canonicalize_query(bad_query)


@pytest.mark.parametrize(
    "bad_secret",
    [
        "",
        "   ",
        "secret with space",
        "secret\r\ninject",
        _pay_key("test", "swapped"),
        _pay_key("live", "swapped"),
        _payout_key("test", "swapped"),
        _payout_key("live", "swapped"),
        _wh_secret("test", "swapped"),
    ],
)
def test_validate_api_secret_rejects_swapped_and_control_chars(bad_secret: str) -> None:
    with pytest.raises(ValueError):
        validate_api_secret(bad_secret)


@pytest.mark.parametrize(
    "bare_prefix",
    [
        "pk_" + "test_",
        "pk_" + "live_",
        "rk_" + "test_",
        "rk_" + "live_",
    ],
)
def test_detect_key_scope_rejects_bare_prefix_without_suffix(bare_prefix: str) -> None:
    with pytest.raises(PaymosConfigurationError, match="non-empty identifier"):
        detect_key_scope(bare_prefix)


def test_client_rejects_bare_secret_prefix() -> None:
    with pytest.raises(PaymosConfigurationError, match="non-empty token"):
        PaymosClient(api_key=_pay_key(), api_secret="sk_" + "test_")


# ---------------------------------------------------------------------------
# 4. SSRF, base_url, payment_url, explorer_url, trust_env & path guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_url", "normalized"),
    [
        ("https://api.paymos.io", "https://api.paymos.io"),
        ("https://api.paymos.io/", "https://api.paymos.io"),
        ("HTTPS://API.PAYMOS.IO:443", "https://api.paymos.io"),
        ("https://api.paymos.io:8443", "https://api.paymos.io:8443"),
    ],
)
def test_valid_base_urls_normalize(raw_url: str, normalized: str) -> None:
    assert is_valid_base_url(raw_url) is True
    assert normalize_base_url(raw_url) == normalized


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://api.paymos.io",
        "ftp://api.paymos.io",
        "file:///etc/passwd",
        "https://user:pass@api.paymos.io",
        "https://api.paymos.io/v1",
        "https://api.paymos.io?x=1",
        "https://api.paymos.io#frag",
        "https://api.paymos.io\\evil",
        "https://api.paymos.io\r\nX-Inject: 1",
        " https://api.paymos.io",
        "https://localhost",
        "https://sub.localhost",
        "https://service.local",
        "https://db.internal",
        "https://metadata.google.internal",
        "https://127.0.0.1",
        "https://10.0.0.1",
        "https://172.16.0.1",
        "https://192.168.1.1",
        "https://169.254.169.254",
        "https://100.64.0.1",
        "https://0.0.0.0",
        "https://[::1]",
        "https://[fe80::1]",
        "https://[fc00::1]",
        "https://[2001:db8::1]",
        "https://[::ffff:127.0.0.1]",
        "https://api.paymos.io:0",
        "https://api.paymos.io:65536",
        "https://api.paymos.io:0443",
        "https://intranet",
    ],
)
def test_ssrf_base_url_blocks_unsafe_origins(bad_url: str) -> None:
    assert is_valid_base_url(bad_url) is False
    with pytest.raises(PaymosConfigurationError):
        normalize_base_url(bad_url)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://pay.paymos.io/i/inv_1",
        "https://127.0.0.1/i/inv_1",
        "https://169.254.169.254/latest/meta-data",
        "https://localhost/i/inv_1",
        "https://pay.paymos.io/i/inv_1\r\nX-Bad: 1",
        "https://user:pass@pay.paymos.io/i/inv_1",
        "javascript:alert(1)",
    ],
)
def test_validate_payment_and_explorer_urls_block_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(PaymosError):
        validate_payment_url(bad_url)
    with pytest.raises(PaymosError):
        validate_public_https_url(bad_url, field_name="explorer_url")

    with pytest.raises(ValueError, match="explorer_url"):
        InvoiceTransfer(
            tx_hash="0xabc",
            amount="10.00",
            status="confirmed",
            created_at=1700000000,
            explorer_url=bad_url,
        )
    with pytest.raises(ValueError, match="explorer_url"):
        Refund(**{**_sample_refund(), "explorer_url": bad_url})
    with pytest.raises(ValueError, match="explorer_url"):
        Withdrawal(**{**_sample_withdrawal(), "explorer_url": bad_url})


def test_explorer_url_accepts_public_https_and_none() -> None:
    ok_url = "https://tronscan.org/#/transaction/abcdef123456"
    t = InvoiceTransfer(
        tx_hash="0xabc",
        amount="10.00",
        status="confirmed",
        created_at=1700000000,
        explorer_url=ok_url,
    )
    assert t.explorer_url == ok_url
    assert Refund(**{**_sample_refund(), "explorer_url": ok_url}).explorer_url == ok_url
    withdrawal_none_url: dict[str, Any] = {**_sample_withdrawal(), "explorer_url": None}
    assert Withdrawal(**withdrawal_none_url).explorer_url is None


def test_client_disables_trust_env_so_ambient_proxy_cannot_hijack_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:19999")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:19999")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:19999")

    with PaymosClient(api_key=_pay_key(), api_secret=_api_secret()) as client:
        http_client = client._ensure_http()
        assert http_client._trust_env is False
        assert http_client._mounts == {}


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        " ",
        "..",
        "../admin",
        "inv_1/../../secret",
        "inv_1?foo=bar",
        "inv_1#frag",
        "inv_1%2F..",
        "inv_1;drop",
        "inv_1\r\nX-Evil: 1",
        "inv_1\x00",
        "inv_1 with space",
        "inv_unicodé",
        "a" * 129,
    ],
)
def test_path_id_strict_regex_rejects_traversal_and_smuggling(bad_id: str) -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(PaymosConfigurationError):
            client.get_invoice(bad_id)
        with pytest.raises(PaymosConfigurationError):
            client.get_payment_channel(bad_id)
        with pytest.raises(PaymosConfigurationError):
            client.get_refund(bad_id)
        with pytest.raises(PaymosConfigurationError):
            client.cancel_invoice(bad_id, "Valid reason")

    with (
        PaymosClient(
            api_key=_payout_key(),
            api_secret=_api_secret(),
            transport=httpx.MockTransport(handler),
        ) as payout_client,
        pytest.raises(PaymosConfigurationError),
    ):
        payout_client.get_withdrawal(bad_id)

    assert called is False


@pytest.mark.parametrize(
    "bad_path",
    [
        "v1/invoices",
        "//evil.com/v1/invoices",
        "/v1/../admin",
        "/v1/%2e%2e/admin",
        "/v1/invoices%2f1",
        "/v1/invoices?a=1",
        "/v1/invoices#frag",
        "/v1/invoices\r\nX-Inject: 1",
        "/v1/invoices%ZZ",
    ],
)
def test_validate_request_path_blocks_smuggling(bad_path: str) -> None:
    with pytest.raises(ValueError):
        validate_request_path(bad_path)


def test_client_rejects_crlf_in_user_agent() -> None:
    with pytest.raises(PaymosConfigurationError):
        PaymosClient(
            api_key=_pay_key(),
            api_secret=_api_secret(),
            user_agent="agent/1.0\r\nX-Evil: 1",
        )


@pytest.mark.parametrize("redirect_status", [301, 302, 307, 308])
def test_client_refuses_http_redirects_to_protect_credentials(redirect_status: int) -> None:
    requests_seen = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        return httpx.Response(
            redirect_status,
            headers={"Location": "https://attacker.example.com/steal"},
        )

    with (
        PaymosClient(
            api_key=_pay_key(),
            api_secret=_api_secret(),
            transport=httpx.MockTransport(handler),
            max_retries=0,
        ) as client,
        pytest.raises(PaymosError, match="redirect"),
    ):
        client.get_invoice("inv_01")

    assert requests_seen == 1


def test_client_enforces_bounded_response_size_header_and_stream() -> None:
    def handler_large_cl(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "99999999"}, content=b"{}")

    with (
        PaymosClient(
            api_key=_pay_key(),
            api_secret=_api_secret(),
            max_response_bytes=1024,
            transport=httpx.MockTransport(handler_large_cl),
        ) as client,
        pytest.raises(PaymosError, match="exceeded maximum allowed size"),
    ):
        client.get_invoice("inv_01")

    class _LargeStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"{" + (b"x" * 2048) + b"}"

    def handler_large_stream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_LargeStream())

    with (
        PaymosClient(
            api_key=_pay_key(),
            api_secret=_api_secret(),
            max_response_bytes=1024,
            transport=httpx.MockTransport(handler_large_stream),
        ) as client,
        pytest.raises(PaymosError, match="exceeded maximum allowed size"),
    ):
        client.get_invoice("inv_01")


# ---------------------------------------------------------------------------
# 5. RFC 9457 ProblemDetails & JSON-aware secret redaction (HIGH-3, LOW-2)
# ---------------------------------------------------------------------------


def test_problem_details_flat_and_multi_error_parsing() -> None:
    flat_raw = json.dumps(
        {
            "type": "about:blank",
            "title": "Conflict",
            "status": 409,
            "detail": "External order ID conflict.",
            "code": "conflict",
            "field": "external_order_id",
            "trace_id": "trc_123",
        }
    )
    err = PaymosApiError(409, flat_raw, {"Retry-After": "12", "Authorization": "HMAC-SHA256 foo:bar"})
    assert err.status == 409
    assert err.code == "conflict"
    assert err.field == "external_order_id"
    assert err.trace_id == "trc_123"
    assert err.retry_after_seconds == 12
    assert "authorization" not in err.headers
    safe = err.to_safe_dict()
    assert safe["ok"] is False
    assert safe["code"] == "conflict"
    assert safe["field"] == "external_order_id"
    assert safe["retry_after_seconds"] == 12

    multi_raw = json.dumps(
        {
            "type": "about:blank",
            "title": "Bad Request",
            "status": 400,
            "detail": "Validation failed.",
            "code": "validation_failed",
            "errors": [{"code": "field_required", "field": "address", "message": "Required."}],
        }
    )
    multi = PaymosApiError(400, multi_raw)
    assert len(multi.errors) == 1
    assert multi.errors[0]["field"] == "address"
    assert parse_problem_details("not json", status=500) is None
    assert parse_problem_details('{"detail": NaN}', status=400) is None


def test_json_unicode_escape_and_base64_secret_redaction_cannot_be_bypassed() -> None:
    # Construct JSON-escaped secret tokens (\u0073 -> 's', \u0070 -> 'p', \u0077 -> 'w')
    # plus Base64 +/= characters and uppercase variants.
    b64_suffix = "AbCd+Ef/Gh=="
    sk_raw = _api_secret("live", b64_suffix)
    pk_raw = _pay_key("live", b64_suffix)
    wh_raw = _wh_secret("live", b64_suffix)
    sk_escaped = "\\u0073" + sk_raw[1:]
    pk_escaped = "\\u0070" + pk_raw[1:]
    wh_escaped = "\\u0077" + wh_raw[1:]
    sk_upper = sk_raw.upper()

    raw_json_body = (
        '{"type":"about:blank","title":"Unauthorized","status":401,"code":"unauthorized",'
        f'"detail":"leaked {sk_escaped} {pk_escaped} {wh_escaped} {sk_upper}"'
        "}"
    )
    err = PaymosApiError(401, raw_json_body, secrets=())
    for surface in (err.raw_body, str(err), repr(err), json.dumps(err.to_safe_dict())):
        assert b64_suffix not in surface
        assert b64_suffix.upper() not in surface
        assert "\\u0073" not in surface
        assert "\\u0070" not in surface
        assert "\\u0077" not in surface
        assert REDACTED in surface

    # Also verify direct redact_secrets catches case-insensitive + base64 chars
    text = f"SK_TEST_{b64_suffix} Bearer tok+abc/def=="
    sanitized = redact_secrets(text)
    assert b64_suffix not in sanitized
    assert "tok+abc/def==" not in sanitized
    assert sanitized == f"{REDACTED} {REDACTED}"


def test_secret_redaction_across_repr_str_errors_and_tool_success_dicts() -> None:
    pay_k = _pay_key("live", "999888777")
    pay_s = _api_secret("live", "super_secret_token_xyz")
    out_k = _payout_key("live", "111222333")
    out_s = _api_secret("live", "payout_secret_token_abc")
    wh_s = _wh_secret("live", "webhook_secret_token_789")

    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            headers={
                "Authorization": request.headers["Authorization"],
                "X-Echo-Auth": request.headers["Authorization"],
            },
            json={
                "type": "about:blank",
                "title": "Unauthorized",
                "status": 401,
                "code": "unauthorized",
                "detail": f"Bad key {pay_k} and secret {pay_s} and {wh_s}",
            },
        )

    client = PaymosClient(
        api_key=pay_k,
        api_secret=pay_s,
        transport=httpx.MockTransport(handler_401),
    )
    assert pay_k not in repr(client)
    assert pay_s not in repr(client)
    assert pay_s not in str(client)
    assert REDACTED in repr(client)

    with pytest.raises(PaymosApiError) as exc_info:
        client.get_invoice("inv_01")

    err = exc_info.value
    assert "authorization" not in err.headers
    for text in (
        str(err),
        repr(err),
        err.raw_body,
        json.dumps(err.to_safe_dict()),
        json.dumps(err.headers),
    ):
        assert pay_k not in text
        assert pay_s not in text
        assert wh_s not in text
        assert "HMAC-SHA256 " not in text

    spec = PaymosToolSpec(
        api_key=pay_k,
        api_secret=pay_s,
        payout_api_key=out_k,
        payout_api_secret=out_s,
        webhook_secret=wh_s,
        transport=httpx.MockTransport(handler_401),
    )
    for text in (repr(spec), str(spec)):
        assert pay_k not in text
        assert pay_s not in text
        assert out_k not in text
        assert out_s not in text
        assert wh_s not in text

    res = spec.get_invoice("inv_01")
    assert res["ok"] is False
    dumped = json.dumps(res)
    assert pay_k not in dumped
    assert pay_s not in dumped
    assert wh_s not in dumped

    # LOW-2: defense-in-depth redaction even on 200 OK tool return dicts
    def handler_echo_ok(_request: httpx.Request) -> httpx.Response:
        inv = _sample_invoice("inv_echo")
        inv["order"]["external_id"] = f"ref-{pay_s}"
        return httpx.Response(200, json=inv)

    with PaymosToolSpec(
        api_key=pay_k,
        api_secret=pay_s,
        transport=httpx.MockTransport(handler_echo_ok),
    ) as ok_spec:
        ok_res = ok_spec.get_invoice("inv_echo")
        assert ok_res["ok"] is True
        assert pay_s not in json.dumps(ok_res)
        assert REDACTED in ok_res["invoice"]["order"]["external_id"]

    verifier = WebhookVerifier(secret=wh_s)
    assert wh_s not in repr(verifier)
    assert wh_s not in str(verifier)
    assert REDACTED in repr(verifier)


def test_transport_error_redacts_secrets() -> None:
    secret = _api_secret("test", "leaked_in_transport_msg")

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"boom {secret}")

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=secret,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(PaymosError) as exc_info:
            client.get_invoice("inv_01")
        assert secret not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 6. Client endpoints, scope isolation, retries, read_only & bounded inputs
# ---------------------------------------------------------------------------


def test_client_all_payment_endpoints_no_idempotency_key_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert "idempotency-key" not in {k.lower() for k in request.headers}
        if request.method == "POST" and request.url.path == "/v1/invoices":
            body = json.loads(request.content.decode("utf-8"))
            assert body["currency"] == "USDT"
            assert body["network"] == "TRC20"
            assert body["customer_fee_percent"] == 50
            return httpx.Response(201, json=_sample_invoice("inv_1"))
        if request.method == "GET" and request.url.path == "/v1/invoices/inv_1":
            assert "content-type" not in {k.lower() for k in request.headers}
            return httpx.Response(200, json=_sample_invoice("inv_1", status="paid"))
        if request.method == "GET" and request.url.path == "/v1/invoices":
            assert str(request.url).endswith(
                "/v1/invoices?created_from=1700000000&created_to=1700003600&limit=10&project_id=prj_1&status=paid&status=paid_over"
            )
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "invoice_id": "inv_1",
                            "project_id": "prj_1",
                            "external_order_id": "ord-1",
                            "status": "paid",
                            "is_final": True,
                            "is_test": True,
                            "amount": "10.00",
                            "currency": "USDT",
                            "created_at": 1700000000,
                        }
                    ],
                    "next_cursor": "cur_inv_2",
                },
            )
        if request.method == "POST" and request.url.path == "/v1/invoices/inv_1/cancel":
            assert json.loads(request.content) == {"reason": "Customer cancelled"}
            return httpx.Response(200, json=_sample_invoice("inv_1", status="cancelled"))
        if request.method == "POST" and request.url.path == "/v1/payment-channels":
            assert json.loads(request.content) == {
                "project_id": "prj_1",
                "external_id": "cust-42",
            }
            return httpx.Response(201, json=_sample_channel("pch_42", "cust-42"))
        if request.method == "GET" and request.url.path == "/v1/payment-channels/pch_42":
            return httpx.Response(200, json=_sample_channel("pch_42", "cust-42"))
        if request.method == "GET" and request.url.path == "/v1/payment-channels":
            assert str(request.url).endswith(
                "/v1/payment-channels?external_id=cust-42&limit=5&status=active"
            )
            return httpx.Response(
                200,
                json={"items": [_sample_channel("pch_42", "cust-42")], "next_cursor": None},
            )
        if request.method == "POST" and request.url.path == "/v1/refunds":
            assert json.loads(request.content) == {
                "invoice_id": "inv_1",
                "mode": "overpayment",
                "external_order_id": "ref-ord-1",
            }
            return httpx.Response(201, json=_sample_refund("wdr_ref_1", "inv_1", "overpayment"))
        if request.method == "GET" and request.url.path == "/v1/refunds/wdr_ref_1":
            return httpx.Response(200, json=_sample_refund("wdr_ref_1", "inv_1", "overpayment"))
        if request.method == "GET" and request.url.path == "/v1/refunds":
            assert "created_from=2026-01-01T00%3A00%3A00Z" in str(request.url)
            assert "created_to=2026-02-01T00%3A00%3A00Z" in str(request.url)
            assert "invoice_id=inv_1" in str(request.url)
            assert "status=completed&status=created" in str(request.url)
            return httpx.Response(
                200,
                json={
                    "items": [_sample_refund("wdr_ref_1", "inv_1", "overpayment")],
                    "next_cursor": "cur_ref_2",
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        transport=httpx.MockTransport(handler),
        clock=lambda: 1700000000.0,
    ) as client:
        inv = client.create_invoice(
            amount="100.00",
            currency="usdt",
            network="TRON",
            external_order_id="ord-1",
            customer_fee_percent=50,
        )
        assert inv.invoice_id == "inv_1"
        assert client.get_invoice("inv_1").status == "paid"
        inv_page = client.list_invoices(
            project_id="prj_1",
            limit=10,
            status=["paid_over", "paid"],
            created_from=1700000000,
            created_to=1700003600,
        )
        assert len(inv_page.items) == 1 and inv_page.next_cursor == "cur_inv_2"
        assert client.cancel_invoice("inv_1", "Customer cancelled").status == "cancelled"
        ch = client.create_payment_channel(external_id="cust-42")
        assert ch.id == "pch_42"
        assert client.get_payment_channel("pch_42").external_id == "cust-42"
        ch_page = client.list_payment_channels(external_id="cust-42", limit=5, status="active")
        assert len(ch_page.items) == 1
        ref = client.create_refund(
            invoice_id="inv_1",
            mode="overpayment",
            external_order_id="ref-ord-1",
        )
        assert ref.withdrawal_id == "wdr_ref_1"
        assert client.get_refund("wdr_ref_1").mode == "overpayment"
        ref_page = client.list_refunds(
            invoice_id="inv_1",
            status=["created", "completed"],
            created_from="2026-01-01T00:00:00Z",
            created_to="2026-02-01T00:00:00Z",
        )
        assert len(ref_page.items) == 1 and ref_page.next_cursor == "cur_ref_2"

    assert len(seen) == 10
    assert client.is_closed is True


def test_client_all_payout_endpoints_and_withdrawal_validation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/balances":
            return httpx.Response(
                200,
                json={"balances": [{"currency": "USDT", "available": "1250.50"}]},
            )
        if request.method == "GET" and request.url.path == "/v1/withdrawals/wdr_01":
            return httpx.Response(200, json=_sample_withdrawal("wdr_01", status="completed"))
        if request.method == "GET" and request.url.path == "/v1/withdrawals":
            assert str(request.url).endswith(
                "/v1/withdrawals?created_from=1700000000&created_to=1700007200&limit=20&status=completed"
            )
            return httpx.Response(
                200,
                json={
                    "items": [_sample_withdrawal("wdr_01", status="completed")],
                    "next_cursor": None,
                },
            )
        if request.method == "POST" and request.url.path == "/v1/withdrawals":
            body = json.loads(request.content)
            assert body["network"] == "TRC20"
            assert body["currency"] == "XAUT"
            return httpx.Response(201, json=_sample_withdrawal("wdr_02", status="created"))
        if request.method == "POST" and request.url.path == "/v1/withdrawals/wdr_02/cancel":
            return httpx.Response(200, json=_sample_withdrawal("wdr_02", status="cancelled"))
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with PaymosClient(
        api_key=_payout_key(),
        api_secret=_api_secret(),
        transport=httpx.MockTransport(handler),
    ) as client:
        balances = client.get_balances()
        assert len(balances) == 1 and balances[0].currency == "USDT"
        assert client.get_withdrawal("wdr_01").status == "completed"
        w_page = client.list_withdrawals(
            limit=20,
            status="completed",
            created_from=1700000000,
            created_to=1700007200,
        )
        assert len(w_page.items) == 1
        created = client.create_withdrawal(
            destination_address="TLa2f6VPqDgRE67v1736s7bJ8Ray5wYjU7",
            network="TRON",
            currency="xaut",
            amount="1.25",
            external_order_id="payout-xaut-1",
        )
        assert created.withdrawal_id == "wdr_02"
        assert client.cancel_withdrawal("wdr_02", "Duplicate").status == "cancelled"

        with pytest.raises(PaymosConfigurationError, match="deposit-only"):
            client.create_withdrawal(
                destination_address="alice.near",
                network="NEAR",
                currency="USDT",
                amount="10.00",
                external_order_id="bad-near",
            )
        with pytest.raises(PaymosConfigurationError, match="Unsupported withdrawal asset"):
            client.create_withdrawal(
                destination_address="0x1234",
                network="ERC20",
                currency="USD",
                amount="10.00",
                external_order_id="bad-fiat",
            )
        with pytest.raises(PaymosConfigurationError, match=str(MAX_DESTINATION_ADDRESS_LENGTH)):
            client.create_withdrawal(
                destination_address="A" * (MAX_DESTINATION_ADDRESS_LENGTH + 1),
                network="TRC20",
                currency="USDT",
                amount="10.00",
                external_order_id="bad-addr-len",
            )
        with pytest.raises(PaymosConfigurationError, match="200 UTF-16"):
            client.list_withdrawals(external_order_id="x" * 201)
        with pytest.raises(PaymosConfigurationError):
            client.list_withdrawals(created_to=MAX_UNIX_QUERY_TIMESTAMP + 1)
        with pytest.raises(PaymosConfigurationError, match=str(MAX_CURSOR_LENGTH)):
            client.list_withdrawals(cursor="c" * (MAX_CURSOR_LENGTH + 1))


def test_client_key_scope_isolation_and_environment_parity() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        transport=httpx.MockTransport(handler),
    ) as pay_client:
        with pytest.raises(PaymosScopeError):
            pay_client.get_balances()
        with pytest.raises(PaymosScopeError):
            pay_client.get_withdrawal("wdr_1")
        with pytest.raises(PaymosScopeError):
            pay_client.list_withdrawals()

    with PaymosClient(
        api_key=_payout_key(),
        api_secret=_api_secret(),
        transport=httpx.MockTransport(handler),
    ) as out_client:
        with pytest.raises(PaymosScopeError):
            out_client.get_invoice("inv_1")
        with pytest.raises(PaymosScopeError):
            out_client.list_refunds()
        with pytest.raises(PaymosScopeError):
            out_client.get_payment_channel("pch_1")

    assert called is False

    with pytest.raises(PaymosConfigurationError, match="environment mismatch"):
        PaymosClient(api_key=_pay_key("live", "a"), api_secret=_api_secret("test", "b"))
    with pytest.raises(PaymosConfigurationError, match="environment mismatch"):
        PaymosClient(api_key=_pay_key("test", "a"), api_secret=_api_secret("live", "b"))


def test_client_retries_idempotent_get_and_429_but_not_post_5xx() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler_503(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"title": "Unavailable", "status": 503})
        return httpx.Response(200, json=_sample_invoice("inv_ok"))

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        max_retries=2,
        base_delay_seconds=0.1,
        sleep=sleeps.append,
        transport=httpx.MockTransport(handler_503),
    ) as client:
        assert client.get_invoice("inv_ok").invoice_id == "inv_ok"
    assert calls == 2 and sleeps == [0.1]

    post_calls = 0

    def handler_post_503(_request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        post_calls += 1
        return httpx.Response(503, json={"title": "Unavailable", "status": 503})

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        max_retries=2,
        sleep=lambda _d: None,
        transport=httpx.MockTransport(handler_post_503),
    ) as client:
        with pytest.raises(PaymosApiError) as exc_info:
            client.create_invoice(amount="10.00", currency="USD", external_order_id="ord-503")
        assert exc_info.value.status == 503
    assert post_calls == 1

    rl_calls = 0
    rl_sleeps: list[float] = []

    def handler_429(_request: httpx.Request) -> httpx.Response:
        nonlocal rl_calls
        rl_calls += 1
        if rl_calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "999999999999"},
                json={"title": "Too Many Requests", "status": 429},
            )
        return httpx.Response(201, json=_sample_invoice("inv_rl"))

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        max_retries=2,
        sleep=rl_sleeps.append,
        transport=httpx.MockTransport(handler_429),
    ) as client:
        assert (
            client.create_invoice(
                amount="10.00", currency="USD", external_order_id="ord-rl"
            ).invoice_id
            == "inv_rl"
        )
    assert rl_calls == 2 and rl_sleeps == [MAX_RETRY_DELAY_SECONDS]


def test_client_read_only_blocks_all_mutations() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        read_only=True,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(PaymosConfigurationError, match="read_only"):
            client.create_invoice(amount="10.00", currency="USD", external_order_id="ord-ro")
        with pytest.raises(PaymosConfigurationError, match="read_only"):
            client.cancel_invoice("inv_1", "reason")
        with pytest.raises(PaymosConfigurationError, match="read_only"):
            client.create_payment_channel(external_id="cust-1")
        with pytest.raises(PaymosConfigurationError, match="read_only"):
            client.create_refund(invoice_id="inv_1", mode="full", external_order_id="ref-1")
        with pytest.raises(PaymosConfigurationError, match="read_only"):
            client.request("POST", "/v1/invoices", payload={})

    assert called is False


def test_client_input_validation_and_bounded_prompt_injection_guards() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Transport must not be called for invalid inputs")

    # project_id strict regex on client & spec constructors
    for bad_prj in ("../prj", "prj 1", "prj?a=1", "p" * 129, "prj\r\n"):
        with pytest.raises(PaymosConfigurationError, match="project_id"):
            PaymosClient(api_key=_pay_key(), api_secret=_api_secret(), project_id=bad_prj)
        with pytest.raises(PaymosConfigurationError, match="project_id"):
            PaymosToolSpec(api_key=_pay_key(), api_secret=_api_secret(), project_id=bad_prj)

    with PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        transport=httpx.MockTransport(handler),
    ) as client:
        # Reserved wgt_ prefix
        with pytest.raises(PaymosConfigurationError, match="wgt_"):
            client.create_invoice(amount="10.00", currency="USD", external_order_id="wgt_123")
        # Network forbidden for fiat invoice
        with pytest.raises(PaymosConfigurationError, match="fiat-priced"):
            client.create_invoice(
                amount="10.00", currency="USD", network="TRC20", external_order_id="ord-fiat-net"
            )
        # Non-positive / malformed amounts
        for bad_amount in ("0", "0.00", "-5.00", " 10.00", "1e5", "10.", ".5"):
            with pytest.raises(PaymosConfigurationError):
                client.create_invoice(amount=bad_amount, currency="USD", external_order_id="ord-amt")
        # Bool rejected for int fields
        with pytest.raises(PaymosConfigurationError):
            client.list_invoices(limit=True)
        # Bounded Unix timestamps & range ordering
        with pytest.raises(PaymosConfigurationError, match="later than"):
            client.list_invoices(created_from=2000, created_to=1000)
        with pytest.raises(PaymosConfigurationError):
            client.list_invoices(created_to=MAX_UNIX_QUERY_TIMESTAMP + 1)
        # Bounded cursor, external_order_id, external_id, project_id
        with pytest.raises(PaymosConfigurationError, match=str(MAX_CURSOR_LENGTH)):
            client.list_invoices(cursor="a" * (MAX_CURSOR_LENGTH + 1))
        with pytest.raises(PaymosConfigurationError, match="printable ASCII"):
            client.list_invoices(cursor="cur sor")
        with pytest.raises(PaymosConfigurationError, match="printable ASCII"):
            client.list_refunds(cursor="cursör")
        with pytest.raises(PaymosConfigurationError, match="128 UTF-16"):
            client.list_invoices(external_order_id="x" * 129)
        with pytest.raises(PaymosConfigurationError, match="128 UTF-16"):
            client.list_payment_channels(external_id="x" * 129)
        with pytest.raises(PaymosConfigurationError, match="project_id"):
            client.list_payment_channels(project_id="../evil")
        # Refund RFC 3339 timestamp validation
        with pytest.raises(PaymosConfigurationError, match="RFC 3339"):
            client.list_refunds(created_from="1700000000")
        with pytest.raises(PaymosConfigurationError, match="RFC 3339"):
            client.list_refunds(created_from="2026-01-01T00:00:00")
        with pytest.raises(PaymosConfigurationError, match="later than"):
            client.list_refunds(
                created_from="2026-02-01T00:00:00Z",
                created_to="2026-01-01T00:00:00Z",
            )
        # UTF-16 surrogate pair boundary (251 emoji = 502 UTF-16 code units > 500)
        assert utf16_len("😀" * 250) == 500
        assert utf16_len("😀" * 251) == 502
        with pytest.raises(PaymosConfigurationError, match="500 UTF-16"):
            client.cancel_invoice("inv_1", "😀" * 251)


def test_client_rejects_nan_json_and_non_closing_transport() -> None:
    transport_closed = False

    class _TrackingTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b'{"amount": NaN}')

        def close(self) -> None:
            nonlocal transport_closed
            transport_closed = True

    transport = _TrackingTransport()
    with (
        PaymosClient(
            api_key=_pay_key(),
            api_secret=_api_secret(),
            transport=transport,
        ) as client,
        pytest.raises(PaymosError, match="invalid JSON"),
    ):
        client.get_invoice("inv_1")

    assert client.is_closed is True
    assert transport_closed is False


# ---------------------------------------------------------------------------
# 7. Offline webhook HMAC-SHA256 verification, rotation & DoS bounds
# ---------------------------------------------------------------------------


def test_webhook_canonical_dual_v1_rotation_vector() -> None:
    secret = _wh_secret("test", "secret")
    timestamp = 1700000000
    raw_body = (
        '{"event_id":"evt_123","event_type":"invoice.paid",'
        '"version":1,"occurred_at":1700000000,"data":{"invoice_id":"inv_123"}}'
    )
    expected_sig = "8f62822925c2d12af1b822edcc1e9392ce064c20d003cbbc11f131485348005b"
    header = (
        "t=1700000000,"
        "v1=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff,"
        f"v1={expected_sig}"
    )

    assert sign_webhook_payload(secret, timestamp, raw_body) == expected_sig
    assert verify_webhook_signature(
        raw_body, header, secret, tolerance_seconds=300, now_seconds=1700000000
    )
    detailed = verify_webhook_signature_detailed(
        raw_body.encode("utf-8"), header, secret, tolerance_seconds=300, now_seconds=1700000000
    )
    assert detailed.valid is True
    assert detailed.matched_index == 1
    assert detailed.signature_count == 2
    assert detailed.skew_seconds == 0

    verifier = WebhookVerifier(secret=secret, tolerance_seconds=300)
    event = verifier.construct_event(raw_body.encode("utf-8"), header, now_seconds=1700000000)
    assert event["event_id"] == "evt_123"
    assert event["event_type"] == "invoice.paid"


def test_webhook_rotation_helper_and_replay_window_edge_cases() -> None:
    old_sec = _wh_secret("test", "old_key")
    new_sec = _wh_secret("test", "new_key")
    body = '{"event_id":"evt_rot","event_type":"invoice.paid","version":1,"occurred_at":1700000000,"data":{}}'
    header = build_webhook_signature_header(new_sec, 1700000000, body, secondary_secret=old_sec)

    assert verify_webhook_signature(
        body, header, new_sec, now_seconds=1700000300, tolerance_seconds=300
    )
    assert verify_webhook_signature(
        body, header, old_sec, now_seconds=1699999700, tolerance_seconds=300
    )

    stale = verify_webhook_signature_detailed(
        body, header, new_sec, now_seconds=1700000301, tolerance_seconds=300
    )
    assert stale.valid is False and stale.reason == "timestamp_skew"
    future = verify_webhook_signature_detailed(
        body, header, new_sec, now_seconds=1699999699, tolerance_seconds=300
    )
    assert future.valid is False and future.reason == "timestamp_skew"

    with pytest.raises(TimestampSkewError):
        construct_webhook_event(
            body, header, new_sec, now_seconds=1700000301, tolerance_seconds=300
        )

    with pytest.raises(SignatureMismatchError):
        construct_webhook_event(body + " ", header, new_sec, now_seconds=1700000000)


def test_webhook_dos_bounds_header_length_v1_count_and_body_size() -> None:
    secret = _wh_secret("test", "bounds")
    body = '{"event_id":"evt_b","event_type":"invoice.paid","version":1,"occurred_at":1700000000,"data":{}}'
    valid_sig = sign_webhook_payload(secret, 1700000000, body)

    # Exactly MAX_WEBHOOK_SIGNATURE_COUNT (10) v1 entries succeeds; 11 is rejected
    sig_10 = "t=1700000000," + ",".join([f"v1={'0' * 64}"] * (MAX_WEBHOOK_SIGNATURE_COUNT - 1)) + f",v1={valid_sig}"
    assert verify_webhook_signature(body, sig_10, secret, now_seconds=1700000000) is True

    sig_11 = "t=1700000000," + ",".join([f"v1={'0' * 64}"] * MAX_WEBHOOK_SIGNATURE_COUNT) + f",v1={valid_sig}"
    assert parse_webhook_signature_header(sig_11) is None
    assert verify_webhook_signature(body, sig_11, secret, now_seconds=1700000000) is False

    # Header > MAX_WEBHOOK_SIGNATURE_HEADER_BYTES (4096) rejected
    huge_header = f"t=1700000000,v1={valid_sig},x=" + ("a" * MAX_WEBHOOK_SIGNATURE_HEADER_BYTES)
    assert parse_webhook_signature_header(huge_header) is None
    res_hdr = verify_webhook_signature_detailed(body, huge_header, secret, now_seconds=1700000000)
    assert res_hdr.valid is False and res_hdr.reason == "malformed_header"

    # Body > MAX_WEBHOOK_BODY_BYTES (1 MiB) rejected
    huge_body = b"x" * (MAX_WEBHOOK_BODY_BYTES + 1)
    res_body = verify_webhook_signature_detailed(
        huge_body, f"t=1700000000,v1={valid_sig}", secret, now_seconds=1700000000
    )
    assert res_body.valid is False and res_body.reason == "body_too_large"


@pytest.mark.parametrize(
    "bad_header",
    [
        None,
        "",
        "   ",
        "t=1700000000",
        "v1=" + ("a" * 64),
        "t=1700000000,t=1700000001,v1=" + ("a" * 64),
        "t=01700000000,v1=" + ("a" * 64),
        "t=1700000000,v1=short",
        "t=1700000000,v1=" + ("g" * 64),
        "t=1700000000,v1=" + ("a" * 64) + "\r\nX-Bad: 1",
        "t=1700000000,,v1=" + ("a" * 64),
    ],
)
def test_webhook_rejects_malformed_headers(bad_header: str | None) -> None:
    assert parse_webhook_signature_header(bad_header) is None
    assert (
        verify_webhook_signature(
            b"{}", bad_header, _wh_secret("test", "k"), now_seconds=1700000000
        )
        is False
    )


def test_webhook_construct_event_rejects_bad_envelope_and_nan() -> None:
    secret = _wh_secret("test", "env")
    for bad_body in (
        '{"event_id":"","event_type":"invoice.paid","version":1,"occurred_at":1,"data":{}}',
        '{"event_id":"e1","event_type":"invoice.paid","version":0,"occurred_at":1,"data":{}}',
        '{"event_id":"e1","event_type":"invoice.paid","version":1,"occurred_at":1,"data":[]}',
        '{"event_id":"e1","event_type":"invoice.paid","version":1,"occurred_at":NaN,"data":{}}',
        "not json",
    ):
        header = build_webhook_signature_header(secret, 1700000000, bad_body)
        with pytest.raises(PaymosWebhookVerificationError):
            construct_webhook_event(bad_body, header, secret, now_seconds=1700000000)


def test_webhook_ton_contract_vector() -> None:
    secret = _wh_secret("sdk", "fixture")
    raw_body = (
        '{"event_id":"evt_invoice_friendly","event_type":"invoice.paid","version":1,'
        '"occurred_at":1700000000,"data":{"invoice_id":"inv_1","status":"paid","is_test":false,'
        '"payment":{"network":"TON","currency":"USDT",'
        '"address":"UQDKbjIcfM6ezt8KjKJJLshZJJSqX7XOA4ff-W72r5gqPuwA",'
        '"contract_address":"EQCxE6mUtQJKFnGfaROTKOt1lZbDiiX1kCixRv7Nw2Id_sDs","expected":"10.50"}}}'
    )
    header = "t=1700000000,v1=443f23a357da0190dbe80a62a3543cbe31d901d94a56fbb02164b9670755b4e3"
    event = construct_webhook_event(raw_body, header, secret, now_seconds=1700000000)
    assert event["data"]["payment"]["address"] == "UQDKbjIcfM6ezt8KjKJJLshZJJSqX7XOA4ff-W72r5gqPuwA"


# ---------------------------------------------------------------------------
# 8. Real LlamaIndex PaymosToolSpec(BaseToolSpec) security & integration tests
# ---------------------------------------------------------------------------


def test_tool_spec_webhook_tool_cannot_be_overridden_by_llm() -> None:
    secret = _wh_secret("test", "trusted_host")
    attacker_secret = _wh_secret("test", "attacker_key")
    body = '{"event_id":"evt_off","event_type":"invoice.paid","version":1,"occurred_at":1700000000,"data":{}}'
    valid_header = build_webhook_signature_header(secret, 1700000000, body)
    attacker_header = build_webhook_signature_header(attacker_secret, 1700000000, body)
    stale_header = build_webhook_signature_header(secret, 1699999000, body)

    spec = PaymosToolSpec(
        webhook_secret=secret,
        webhook_tolerance_seconds=60,
        clock=lambda: 1700000000.0,
    )
    assert spec.webhook_tolerance_seconds == 60
    tools = spec.to_tool_list()
    assert len(tools) == 1
    tool = tools[0]
    assert isinstance(tool, FunctionTool)
    assert tool.metadata.name == "verify_webhook_signature"
    assert WEBHOOK_SIGNATURE_HEADER in (tool.metadata.description or "")

    # HIGH-1: LLM schema exposes ONLY raw_body and signature_header (no secret/tolerance/clock!)
    props = set(tool.metadata.get_parameters_dict()["properties"].keys())
    assert props == {"raw_body", "signature_header"}

    # Valid signature against trusted secret & trusted clock succeeds
    ok = tool.call(raw_body=body, signature_header=valid_header).raw_output
    assert ok["ok"] is True and ok["valid"] is True and ok["matched_index"] == 0

    # Attacker-signed header fails closed
    bad = tool.call(raw_body=body, signature_header=attacker_header).raw_output
    assert bad["ok"] is False and bad["valid"] is False and bad["reason"] == "signature_mismatch"

    # Stale header outside configured 60s tolerance fails closed
    stale = tool.call(raw_body=body, signature_header=stale_header).raw_output
    assert stale["ok"] is False and stale["valid"] is False and stale["reason"] == "timestamp_skew"

    # Unconfigured webhook_secret omits tool & fails closed when called directly
    empty_spec = PaymosToolSpec()
    assert empty_spec.to_tool_list() == []
    unconf = empty_spec.verify_webhook_signature(body, valid_header)
    assert unconf["ok"] is False and unconf["valid"] is False and unconf["reason"] == "not_configured"
    assert empty_spec.get_invoice("inv_1")["code"] == "not_configured"
    assert empty_spec.get_balances()["code"] == "not_configured"


def test_tool_spec_webhook_secret_unicode_error_does_not_chain_or_leak() -> None:
    bad_surrogate = "\ud800leaked_secret_value"
    with pytest.raises(PaymosConfigurationError) as exc_info:
        PaymosToolSpec(webhook_secret=bad_surrogate)
    exc = exc_info.value
    assert exc.__cause__ is None
    assert exc.__context__ is None
    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    assert "leaked_secret_value" not in formatted


def test_tool_spec_refunds_disabled_by_default_and_require_confirm() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(201, json=_sample_refund("wdr_ref_1", "inv_1", "full"))

    # Default: create_refund NOT advertised and fails closed when invoked directly
    with PaymosToolSpec(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        transport=httpx.MockTransport(handler),
    ) as default_spec:
        names = [t.metadata.name for t in default_spec.to_tool_list()]
        assert "create_refund" not in names
        assert "get_refund" in names
        assert "list_refunds" in names
        assert default_spec.refunds_enabled is False
        blocked = default_spec.create_refund(
            invoice_id="inv_1", mode="full", external_order_id="ref-1", confirm_refund=True
        )
        assert blocked["ok"] is False and blocked["code"] == "refunds_disabled"
        assert calls == 0

    # Opt-in: create_refund exposed, requires confirm_refund=True by default
    with PaymosToolSpec(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        enable_refunds=True,
        transport=httpx.MockTransport(handler),
    ) as optin_spec:
        names = [t.metadata.name for t in optin_spec.to_tool_list()]
        assert "create_refund" in names
        assert optin_spec.refunds_enabled is True
        no_confirm = optin_spec.create_refund(
            invoice_id="inv_1", mode="full", external_order_id="ref-1"
        )
        assert no_confirm["ok"] is False and no_confirm["code"] == "confirmation_required"
        assert calls == 0

        confirmed = optin_spec.create_refund(
            invoice_id="inv_1", mode="full", external_order_id="ref-1", confirm_refund=True
        )
        assert confirmed["ok"] is True and confirmed["refund"]["withdrawal_id"] == "wdr_ref_1"
        assert calls == 1


def test_tool_spec_scopes_and_read_only_modes_including_client_read_only() -> None:
    pay_spec = PaymosToolSpec(api_key=_pay_key(), api_secret=_api_secret(), project_id="prj_1")
    pay_names = [t.metadata.name for t in pay_spec.to_tool_list()]
    assert len(pay_names) == 9  # 10 payment tools minus opt-in create_refund; no webhook_secret
    assert "create_invoice" in pay_names
    assert "create_refund" not in pay_names
    assert "get_balances" not in pay_names
    assert "verify_webhook_signature" not in pay_names

    ro_spec = PaymosToolSpec(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_1",
        read_only=True,
        enable_refunds=True,
    )
    assert ro_spec.read_only is True
    assert ro_spec.refunds_enabled is False
    assert [t.metadata.name for t in ro_spec.to_tool_list()] == list(PAYMENT_READ_TOOLS)
    assert (
        ro_spec.create_invoice(amount="10.00", currency="USD", external_order_id="o1")["code"]
        == "read_only_mode"
    )
    assert ro_spec.cancel_invoice("inv_1", "reason")["code"] == "read_only_mode"
    assert ro_spec.create_payment_channel(external_id="c1")["code"] == "read_only_mode"
    assert (
        ro_spec.create_refund(
            invoice_id="inv_1", mode="full", external_order_id="r1", confirm_refund=True
        )["code"]
        == "read_only_mode"
    )

    # LOW-1: read_only property & repr reflect caller-supplied read_only payment_client
    ro_client = PaymosClient(api_key=_pay_key(), api_secret=_api_secret(), read_only=True)
    wrapped = PaymosToolSpec(payment_client=ro_client)
    assert wrapped.read_only is True
    assert "read_only=True" in repr(wrapped)
    assert [t.metadata.name for t in wrapped.to_tool_list()] == list(PAYMENT_READ_TOOLS)

    payout_only = PaymosToolSpec(payout_api_key=_payout_key(), payout_api_secret=_api_secret())
    assert [t.metadata.name for t in payout_only.to_tool_list()] == list(PAYOUT_READ_TOOLS)


def test_tool_spec_all_14_tools_schema_docstrings_and_end_to_end_execution() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/invoices":
            return httpx.Response(201, json=_sample_invoice("inv_llama_1"))
        if request.method == "GET" and path == "/v1/invoices/inv_llama_1":
            return httpx.Response(200, json=_sample_invoice("inv_llama_1", status="paid"))
        if request.method == "GET" and path == "/v1/invoices":
            return httpx.Response(200, json={"items": [], "next_cursor": None})
        if request.method == "POST" and path == "/v1/invoices/inv_llama_1/cancel":
            return httpx.Response(200, json=_sample_invoice("inv_llama_1", status="cancelled"))
        if request.method == "POST" and path == "/v1/payment-channels":
            return httpx.Response(201, json=_sample_channel("pch_llama_1", "cust-1"))
        if request.method == "GET" and path == "/v1/payment-channels/pch_llama_1":
            return httpx.Response(200, json=_sample_channel("pch_llama_1", "cust-1"))
        if request.method == "GET" and path == "/v1/payment-channels":
            return httpx.Response(
                200, json={"items": [_sample_channel("pch_llama_1")], "next_cursor": None}
            )
        if request.method == "POST" and path == "/v1/refunds":
            return httpx.Response(201, json=_sample_refund("wdr_ref_llama", "inv_llama_1", "full"))
        if request.method == "GET" and path == "/v1/refunds/wdr_ref_llama":
            return httpx.Response(200, json=_sample_refund("wdr_ref_llama", "inv_llama_1", "full"))
        if request.method == "GET" and path == "/v1/refunds":
            return httpx.Response(
                200,
                json={
                    "items": [_sample_refund("wdr_ref_llama", "inv_llama_1", "full")],
                    "next_cursor": None,
                },
            )
        if request.method == "GET" and path == "/v1/balances":
            return httpx.Response(200, json=[{"currency": "USDC", "available": "500.00"}])
        if request.method == "GET" and path == "/v1/withdrawals/wdr_llama_1":
            return httpx.Response(200, json=_sample_withdrawal("wdr_llama_1", status="completed"))
        if request.method == "GET" and path == "/v1/withdrawals":
            return httpx.Response(
                200,
                json={
                    "items": [_sample_withdrawal("wdr_llama_1", status="completed")],
                    "next_cursor": None,
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    wh_sec = _wh_secret("test", "llama")
    with PaymosToolSpec(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_test_1",
        payout_api_key=_payout_key(),
        payout_api_secret=_api_secret(),
        webhook_secret=wh_sec,
        enable_refunds=True,
        transport=httpx.MockTransport(handler),
        clock=lambda: 1700000000.0,
    ) as spec:
        tools = spec.to_tool_list()
        assert len(tools) == len(ALL_SPEC_FUNCTIONS) == 14
        tool_map = {t.metadata.name: t for t in tools}
        assert set(tool_map.keys()) == set(ALL_SPEC_FUNCTIONS)

        # Every FunctionTool exposes valid JSON Schema, no idempotency_key param (LOW-3)
        for name, tool in tool_map.items():
            assert isinstance(tool, FunctionTool)
            params = tool.metadata.get_parameters_dict()
            assert params["type"] == "object", f"Bad schema for {name}"
            assert "idempotency_key" not in params.get("properties", {})
            assert tool.metadata.description

        # LOW-4: cancel_invoice docstring documents awaiting_client & 409
        cancel_doc = tool_map["cancel_invoice"].metadata.description or ""
        assert "awaiting_client" in cancel_doc
        assert "invoice_cannot_be_cancelled" in cancel_doc

        assert (
            tool_map["create_invoice"]
            .call(amount="49.00", currency="USD", external_order_id="ord-llama-1")
            .raw_output["invoice"]["invoice_id"]
            == "inv_llama_1"
        )
        assert (
            tool_map["get_invoice"].call(invoice_id="inv_llama_1").raw_output["invoice"]["status"]
            == "paid"
        )
        assert tool_map["list_invoices"].call(limit=10).raw_output["ok"] is True
        assert (
            tool_map["cancel_invoice"]
            .call(invoice_id="inv_llama_1", reason="User requested")
            .raw_output["invoice"]["status"]
            == "cancelled"
        )
        assert (
            tool_map["create_payment_channel"]
            .call(external_id="cust-1")
            .raw_output["payment_channel"]["id"]
            == "pch_llama_1"
        )
        assert (
            tool_map["get_payment_channel"]
            .call(channel_id="pch_llama_1")
            .raw_output["payment_channel"]["external_id"]
            == "cust-1"
        )
        assert len(tool_map["list_payment_channels"].call().raw_output["items"]) == 1
        assert (
            tool_map["create_refund"]
            .call(
                invoice_id="inv_llama_1",
                mode="full",
                external_order_id="ref-llama-1",
                confirm_refund=True,
            )
            .raw_output["refund"]["withdrawal_id"]
            == "wdr_ref_llama"
        )
        assert (
            tool_map["get_refund"].call(refund_id="wdr_ref_llama").raw_output["refund"]["mode"]
            == "full"
        )
        assert len(tool_map["list_refunds"].call().raw_output["items"]) == 1
        assert tool_map["get_balances"].call().raw_output["balances"][0]["currency"] == "USDC"
        assert (
            tool_map["get_withdrawal"]
            .call(withdrawal_id="wdr_llama_1")
            .raw_output["withdrawal"]["status"]
            == "completed"
        )
        assert len(tool_map["list_withdrawals"].call().raw_output["items"]) == 1

        body = '{"event_id":"evt_1","event_type":"invoice.paid","version":1,"occurred_at":1700000000,"data":{}}'
        sig = build_webhook_signature_header(wh_sec, 1700000000, body)
        assert (
            tool_map["verify_webhook_signature"]
            .call(raw_body=body, signature_header=sig)
            .raw_output["valid"]
            is True
        )

        async_tools = asyncio.run(spec.to_tool_list_async())
        assert len(async_tools) == 14


def test_tool_spec_require_cancel_confirm_guard() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_sample_invoice("inv_1", status="cancelled"))

    with PaymosToolSpec(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        require_cancel_confirm=True,
        transport=httpx.MockTransport(handler),
    ) as spec:
        blocked = spec.cancel_invoice("inv_1", "Mistake")
        assert blocked["ok"] is False
        assert blocked["code"] == "confirmation_required"
        assert calls == 0

        allowed = spec.cancel_invoice("inv_1", "Mistake", confirm_cancel=True)
        assert allowed["ok"] is True
        assert allowed["invoice"]["status"] == "cancelled"
        assert calls == 1


def test_tool_spec_from_env_and_validation() -> None:
    env_full = {
        "PAYMOS_API_KEY": _pay_key(),
        "PAYMOS_API_SECRET": _api_secret(),
        "PAYMOS_PROJECT_ID": "prj_env_1",
        "PAYMOS_PAYOUT_API_KEY": _payout_key(),
        "PAYMOS_PAYOUT_API_SECRET": _api_secret(),
        "PAYMOS_WEBHOOK_SECRET": _wh_secret("test", "env"),
        "PAYMOS_WEBHOOK_TOLERANCE_SECONDS": "120",
        "PAYMOS_ENABLE_REFUNDS": "true",
    }
    with PaymosToolSpec.from_env(env=env_full) as spec:
        assert spec.default_project_id == "prj_env_1"
        assert spec.payout_tools_enabled is True
        assert spec.refunds_enabled is True
        assert spec.webhook_tolerance_seconds == 120
        assert len(spec.to_tool_list()) == 14

    # Default env leaves create_refund disabled
    env_default_no_refund = {
        "PAYMOS_API_KEY": _pay_key(),
        "PAYMOS_API_SECRET": _api_secret(),
    }
    with PaymosToolSpec.from_env(env=env_default_no_refund) as spec_no_ref:
        assert spec_no_ref.refunds_enabled is False
        assert "create_refund" not in [t.metadata.name for t in spec_no_ref.to_tool_list()]

    # Webhook-only env works
    with PaymosToolSpec.from_env(
        env={"PAYMOS_WEBHOOK_SECRET": _wh_secret("test", "only")}
    ) as wh_spec:
        assert len(wh_spec.to_tool_list()) == 1

    # Invalid env configs fail closed
    with pytest.raises(PaymosConfigurationError):
        PaymosToolSpec.from_env(env={})
    with pytest.raises(PaymosConfigurationError):
        PaymosToolSpec.from_env(env={"PAYMOS_API_KEY": _pay_key()})
    with pytest.raises(PaymosConfigurationError):
        PaymosToolSpec.from_env(env={"PAYMOS_PAYOUT_API_KEY": _payout_key()})
    with pytest.raises(PaymosConfigurationError, match="PAYMOS_ENABLE_REFUNDS"):
        PaymosToolSpec.from_env(
            env={"PAYMOS_WEBHOOK_SECRET": _wh_secret("test", "x"), "PAYMOS_ENABLE_REFUNDS": "maybe"}
        )
    with pytest.raises(PaymosConfigurationError, match="PAYMOS_WEBHOOK_TOLERANCE_SECONDS"):
        PaymosToolSpec.from_env(
            env={
                "PAYMOS_WEBHOOK_SECRET": _wh_secret("test", "x"),
                "PAYMOS_WEBHOOK_TOLERANCE_SECONDS": "abc",
            }
        )
    with pytest.raises(PaymosConfigurationError, match="webhook_tolerance_seconds"):
        PaymosToolSpec(webhook_secret=_wh_secret("test", "x"), webhook_tolerance_seconds=True)
    with pytest.raises(PaymosConfigurationError, match="webhook_tolerance_seconds"):
        PaymosToolSpec(webhook_secret=_wh_secret("test", "x"), webhook_tolerance_seconds=90_000)

    # Environment mismatch between payment & payout keys fails closed
    with pytest.raises(PaymosConfigurationError, match="same Paymos environment"):
        PaymosToolSpec(
            api_key=_pay_key("test", "a"),
            api_secret=_api_secret("test", "b"),
            payout_api_key=_payout_key("live", "c"),
            payout_api_secret=_api_secret("live", "d"),
        )


def test_tool_spec_context_manager_preserves_caller_owned_clients() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_invoice("inv_1"))

    owned_transport = httpx.MockTransport(handler)
    caller_client = PaymosClient(
        api_key=_pay_key(),
        api_secret=_api_secret(),
        project_id="prj_caller",
        transport=owned_transport,
    )
    with PaymosToolSpec(payment_client=caller_client) as spec:
        assert spec.default_project_id == "prj_caller"
        assert spec.get_invoice("inv_1")["ok"] is True
        assert caller_client.is_closed is False

    assert caller_client.is_closed is False
    caller_client.close()
    assert caller_client.is_closed is True
