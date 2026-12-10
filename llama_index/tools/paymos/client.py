"""Synchronous SSRF-hardened httpx client for the Paymos Merchant API (/v1/*)."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from .constants import (
    DEFAULT_BASE_DELAY_SECONDS,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    REDACTED,
    TIMESTAMP_HEADER,
    USER_AGENT,
)
from .models import (
    Balance,
    CancelInvoiceInput,
    CancelWithdrawalInput,
    CreateInvoiceInput,
    CreatePaymentChannelInput,
    CreateRefundInput,
    CreateWithdrawalInput,
    GetInvoiceInput,
    GetPaymentChannelInput,
    GetRefundInput,
    GetWithdrawalInput,
    Invoice,
    InvoicePage,
    InvoiceProductInput,
    ListInvoicesInput,
    ListPaymentChannelsInput,
    ListRefundsInput,
    ListWithdrawalsInput,
    PaymentChannel,
    PaymentChannelPage,
    Refund,
    RefundPage,
    Withdrawal,
    WithdrawalPage,
    format_validation_error,
)
from .signing import (
    PaymosApiError,
    PaymosConfigurationError,
    PaymosError,
    PaymosScopeError,
    canonicalize_query,
    encode_path_segment,
    mask_api_key,
    normalize_base_url,
    parse_retry_after_seconds,
    redact_secrets,
    sign_request,
    validate_api_key,
    validate_api_secret,
    validate_payment_url,
    validate_request_path,
    validate_user_agent,
)

KeyScope = Literal["payment", "payout"]
_ModelT = TypeVar("_ModelT", bound=BaseModel)

_ASCII_METHOD_RE = re.compile(r"^[A-Za-z]+$", re.ASCII)
_PATH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$", re.ASCII)

_PAYMENT_KEY_PREFIXES: tuple[str, str] = ("pk_" + "live_", "pk_" + "test_")
_PAYOUT_KEY_PREFIXES: tuple[str, str] = ("rk_" + "live_", "rk_" + "test_")
_SANDBOX_KEY_PREFIXES: tuple[str, str] = ("pk_" + "test_", "rk_" + "test_")
_SANDBOX_SECRET_PREFIX: str = "sk_" + "test_"
_LIVE_SECRET_PREFIX: str = "sk_" + "live_"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token!r}")


def detect_key_scope(api_key: str) -> KeyScope:
    """Infer the Paymos API key scope from its canonical prefix.

    - ``pk_live_*`` / ``pk_test_*`` -> ``"payment"`` (invoices, refunds, payment channels)
    - ``rk_live_*`` / ``rk_test_*`` -> ``"payout"`` (balances, withdrawals)
    """
    for prefix in _PAYMENT_KEY_PREFIXES:
        if api_key.startswith(prefix):
            if len(api_key) <= len(prefix):
                raise PaymosConfigurationError(
                    "Paymos Payment API key must include a non-empty identifier after its prefix."
                )
            return "payment"
    for prefix in _PAYOUT_KEY_PREFIXES:
        if api_key.startswith(prefix):
            if len(api_key) <= len(prefix):
                raise PaymosConfigurationError(
                    "Paymos Payout API key must include a non-empty identifier after its prefix."
                )
            return "payout"
    if api_key.startswith(("sk_", "whsec_")):
        raise PaymosConfigurationError(
            "Received a secret token where a Paymos API key ID (pk_* or rk_*) was expected."
        )
    raise PaymosConfigurationError(
        "Unrecognized Paymos API key prefix: expected pk_* (Payment key) or rk_* (Payout key)."
    )


def _validate_secret_environment_parity(api_key: str, api_secret: str) -> None:
    """Fail closed if a live/test secret disagrees with the ``api_key`` environment."""
    if api_secret in (_SANDBOX_SECRET_PREFIX, _LIVE_SECRET_PREFIX):
        raise PaymosConfigurationError(
            "Paymos API secret must include a non-empty token after its prefix."
        )
    key_is_sandbox = api_key.startswith(_SANDBOX_KEY_PREFIXES)
    if api_secret.startswith(_SANDBOX_SECRET_PREFIX) and not key_is_sandbox:
        raise PaymosConfigurationError(
            "Credential environment mismatch: cannot pair a live API key with a Sandbox secret."
        )
    if api_secret.startswith(_LIVE_SECRET_PREFIX) and key_is_sandbox:
        raise PaymosConfigurationError(
            "Credential environment mismatch: cannot pair a Sandbox API key with a live secret."
        )


def _is_idempotent_method(method: str) -> bool:
    return method in {"GET", "HEAD", "OPTIONS"}


def _is_retryable_429_method(method: str) -> bool:
    return method in {"GET", "HEAD", "OPTIONS", "POST"}


class _NonClosingTransport(httpx.BaseTransport):
    """Proxy wrapping a caller-owned ``httpx.BaseTransport`` so ``close()`` never closes it."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(request)

    def close(self) -> None:
        return None


class _HttpPoolHolder:
    """Lock-guarded holder for a lazily created ``httpx.Client`` without referencing ``PaymosClient``."""

    __slots__ = ("lock", "client")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.client: httpx.Client | None = None

    def close(self) -> None:
        with self.lock:
            http_client = self.client
            self.client = None
        if http_client is not None and not http_client.is_closed:
            http_client.close()


def _close_http_holder(holder: _HttpPoolHolder) -> None:
    holder.close()


class PaymosClient:
    """Synchronous canonical HMAC-SHA256 client for the Paymos Merchant API (``https://api.paymos.io``).

    Enforces:
    - Single public HTTPS origin (``https://api.paymos.io`` for both Sandbox ``*_test_*`` and Production ``*_live_*``)
    - ``follow_redirects=False`` and ``verify=True`` on the lazily instantiated ``httpx.Client``
    - Strict ``pk_*`` (Payment) vs ``rk_*`` (Payout) key scope isolation (fail closed locally with ``PaymosScopeError``)
    - Optional ``read_only`` mode blocking all mutating API calls locally before any network request
    - Idempotent-only retries on transport/5xx errors (``GET``/``HEAD``/``OPTIONS``) and 429 retries honoring ``Retry-After``
    - Strict JSON parsing rejecting ``NaN``/``Infinity`` and bounded response reads (5 MiB max by default)
    - Full secret redaction in ``repr()``, ``str()``, exceptions, and structured error payloads
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        project_id: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        read_only: bool = False,
        user_agent: str = USER_AGENT,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        init_err: str | None = None
        raw_secrets = tuple(s for s in (api_key, api_secret) if isinstance(s, str) and s)
        clean_key = ""
        clean_secret = ""
        clean_ua = ""
        try:
            clean_key = validate_api_key(api_key)
            clean_secret = validate_api_secret(api_secret)
            clean_ua = validate_user_agent(user_agent)
        except ValueError as exc:
            init_err = redact_secrets(str(exc), raw_secrets)
        if init_err is not None:
            raise PaymosConfigurationError(init_err)

        self._api_key = clean_key
        self._api_secret = clean_secret
        self._user_agent = clean_ua
        self.key_scope: KeyScope = detect_key_scope(self._api_key)
        _validate_secret_environment_parity(self._api_key, self._api_secret)
        self.base_url = normalize_base_url(base_url)

        if project_id is None:
            self.project_id: str | None = None
        else:
            if not isinstance(project_id, str) or not _PATH_ID_RE.fullmatch(project_id):
                raise PaymosConfigurationError(
                    "project_id must match ^[A-Za-z0-9_-]{1,128}$."
                )
            self.project_id = project_id

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise PaymosConfigurationError("timeout_seconds must be a positive finite number.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise PaymosConfigurationError("max_retries must be a non-negative integer.")
        if (
            isinstance(base_delay_seconds, bool)
            or not isinstance(base_delay_seconds, (int, float))
            or not math.isfinite(base_delay_seconds)
            or base_delay_seconds < 0
        ):
            raise PaymosConfigurationError(
                "base_delay_seconds must be a non-negative finite number."
            )
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise PaymosConfigurationError("max_response_bytes must be a positive integer.")
        if not isinstance(read_only, bool):
            raise PaymosConfigurationError("read_only must be a boolean.")

        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max_retries
        self.base_delay_seconds = float(base_delay_seconds)
        self.max_response_bytes = max_response_bytes
        self.read_only = read_only
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep
        self._base_origin = urlsplit(self.base_url)
        self._transport: _NonClosingTransport | None = (
            _NonClosingTransport(transport) if transport is not None else None
        )
        self._http_holder = _HttpPoolHolder()
        self._http_lock = self._http_holder.lock
        self._finalizer = weakref.finalize(self, _close_http_holder, self._http_holder)

    def _ensure_http(self) -> httpx.Client:
        """Lazily create or recreate the underlying ``httpx.Client`` thread-safely."""
        with self._http_lock:
            http_client = self._http_holder.client
            if http_client is None or http_client.is_closed:
                http_client = httpx.Client(
                    timeout=self.timeout_seconds,
                    follow_redirects=False,
                    verify=True,
                    trust_env=False,
                    transport=self._transport,
                )
                self._http_holder.client = http_client
            return http_client

    @property
    def is_closed(self) -> bool:
        """Return ``True`` when no active ``httpx.Client`` connection pool is open."""
        with self._http_lock:
            http_client = self._http_holder.client
            return http_client is None or http_client.is_closed

    @property
    def is_sandbox(self) -> bool:
        """Return ``True`` when using a Sandbox credential (``pk_test_*`` or ``rk_test_*``)."""
        return self._api_key.startswith(_SANDBOX_KEY_PREFIXES)

    def __repr__(self) -> str:
        return (
            f"PaymosClient("
            f"base_url={self.base_url!r}, "
            f"key_scope={self.key_scope!r}, "
            f"project_id={self.project_id!r}, "
            f"read_only={self.read_only!r}, "
            f"api_key={mask_api_key(self._api_key)!r}, "
            f"api_secret={REDACTED!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def __enter__(self) -> PaymosClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying ``httpx.Client`` connection pool if open."""
        self._http_holder.close()

    def _validate_input(self, model_cls: type[_ModelT], data: Mapping[str, Any]) -> _ModelT:
        """Validate typed request inputs without leaking secrets or chaining ``ValidationError``."""
        validation_err: str | None = None
        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            validation_err = format_validation_error(exc, self._secrets())
        raise PaymosConfigurationError(validation_err)

    def _validate_response(self, model_cls: type[_ModelT], raw: Any, operation: str) -> _ModelT:
        """Validate an API response payload without leaking raw response fields or chaining exceptions."""
        validated: _ModelT | None = None
        try:
            validated = model_cls.model_validate(raw)
        except ValidationError:
            validated = None
        if validated is None:
            raise PaymosError(
                f"Paymos API returned an unexpected response shape for {operation}."
            )
        return validated

    def _secrets(self) -> tuple[str, ...]:
        return (self._api_secret, self._api_key)

    def _require_scope(self, required: KeyScope, operation: str) -> None:
        if self.key_scope != required:
            if required == "payment":
                raise PaymosScopeError(
                    f"Operation '{operation}' requires a Paymos Payment API key (pk_*), "
                    f"not a Payout key ({mask_api_key(self._api_key)})."
                )
            raise PaymosScopeError(
                f"Operation '{operation}' requires a Paymos Payout API key (rk_*), "
                f"not a Payment key ({mask_api_key(self._api_key)})."
            )

    def _require_writable(self, operation: str) -> None:
        if self.read_only:
            raise PaymosConfigurationError(
                f"Client is configured in read_only mode; mutating operation '{operation}' is disabled."
            )

    def _read_bounded_response(self, response: httpx.Response) -> bytes:
        raw_cl = response.headers.get("content-length")
        if raw_cl is not None:
            try:
                declared = int(raw_cl.strip())
            except ValueError:
                declared = None
            if declared is not None and declared > self.max_response_bytes:
                raise PaymosError(
                    f"Paymos API response exceeded maximum allowed size of {self.max_response_bytes} bytes."
                )

        buf = bytearray()
        for chunk in response.iter_bytes(chunk_size=16_384):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > self.max_response_bytes:
                raise PaymosError(
                    f"Paymos API response exceeded maximum allowed size of {self.max_response_bytes} bytes."
                )
        return bytes(buf)

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | str | None = None,
        payload: Mapping[str, Any] | None = None,
        max_retries: int | None = None,
    ) -> Any:
        """Execute a canonically signed Paymos Merchant API request."""
        if not isinstance(method, str) or not _ASCII_METHOD_RE.fullmatch(method):
            raise PaymosConfigurationError(
                "HTTP method must be a non-empty ASCII alphabetic token."
            )
        upper_method = method.upper()

        if self.read_only and not _is_idempotent_method(upper_method):
            raise PaymosConfigurationError(
                f"Client is configured in read_only mode; HTTP {upper_method} requests are disabled."
            )

        path_err: str | None = None
        clean_path = ""
        try:
            clean_path = validate_request_path(path)
        except ValueError as exc:
            path_err = redact_secrets(str(exc), self._secrets())
        if path_err is not None:
            raise PaymosConfigurationError(path_err)

        query_err: str | None = None
        query_str = ""
        try:
            query_str = canonicalize_query(query)
        except (TypeError, ValueError) as exc:
            query_err = redact_secrets(str(exc), self._secrets())
        if query_err is not None:
            raise PaymosConfigurationError(query_err)

        if payload is None:
            body_bytes: bytes | None = None
        else:
            if not isinstance(payload, Mapping):
                raise PaymosConfigurationError(
                    "Request payload must be a JSON object mapping or None."
                )
            payload_err: str | None = None
            body_bytes = None
            try:
                body_text = json.dumps(
                    payload,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                body_bytes = body_text.encode("utf-8")
            except (TypeError, ValueError, UnicodeEncodeError) as exc:
                payload_err = redact_secrets(
                    f"Request payload could not be serialized to strict JSON: {exc}",
                    self._secrets(),
                )
            if payload_err is not None:
                raise PaymosConfigurationError(payload_err)

        url = f"{self.base_url}{clean_path}{query_str}"
        parsed_target = urlsplit(url)
        if (
            parsed_target.scheme != self._base_origin.scheme
            or parsed_target.netloc != self._base_origin.netloc
        ):
            raise PaymosConfigurationError(
                "Constructed request URL does not match configured base_url origin."
            )

        retries = self.max_retries if max_retries is None else max_retries
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise PaymosConfigurationError("max_retries must be a non-negative integer.")

        for attempt in range(retries + 1):
            timestamp = int(self._clock())
            sign_err: str | None = None
            signed = None
            try:
                signed = sign_request(
                    api_key=self._api_key,
                    api_secret=self._api_secret,
                    timestamp=timestamp,
                    method=upper_method,
                    path=clean_path,
                    query=query_str,
                    body=body_bytes if body_bytes is not None else b"",
                )
            except (TypeError, ValueError) as exc:
                sign_err = redact_secrets(str(exc), self._secrets())
            if sign_err is not None or signed is None:
                raise PaymosConfigurationError(sign_err or "Failed to sign Paymos request.")

            headers: dict[str, str] = {
                "Authorization": signed.authorization,
                TIMESTAMP_HEADER: signed.timestamp,
                "Accept": "application/json",
                "User-Agent": self._user_agent,
            }
            if body_bytes is not None:
                headers["Content-Type"] = "application/json"

            http_client = self._ensure_http()
            transport_err: str | None = None
            retry_delay: float | None = None
            status_code = 0
            resp_headers: dict[str, str] = {}
            raw_bytes = b""
            try:
                with http_client.stream(
                    method=upper_method,
                    url=url,
                    headers=headers,
                    content=body_bytes,
                ) as response:
                    status_code = int(response.status_code)
                    resp_headers = dict(response.headers.items())
                    if 300 <= status_code < 400:
                        raise PaymosError(
                            f"Paymos API returned unexpected HTTP redirect ({status_code}); "
                            "redirects are refused to protect API credentials."
                        )
                    raw_bytes = self._read_bounded_response(response)
            except PaymosError:
                raise
            except httpx.HTTPError as exc:
                if attempt < retries and _is_idempotent_method(upper_method):
                    retry_delay = min(
                        self.base_delay_seconds * (2 ** min(attempt, 30)),
                        MAX_RETRY_DELAY_SECONDS,
                    )
                else:
                    transport_err = redact_secrets(
                        f"Paymos request failed: {exc}", self._secrets()
                    )
            if retry_delay is not None:
                if retry_delay > 0:
                    self._sleep(retry_delay)
                continue
            if transport_err is not None:
                raise PaymosError(transport_err)

            should_retry = (
                status_code == 429 and _is_retryable_429_method(upper_method)
            ) or (500 <= status_code <= 599 and _is_idempotent_method(upper_method))

            if attempt < retries and should_retry:
                retry_after = parse_retry_after_seconds(resp_headers)
                backoff = self.base_delay_seconds * (2 ** min(attempt, 30))
                delay = min(max(backoff, retry_after or 0.0), MAX_RETRY_DELAY_SECONDS)
                if delay > 0:
                    self._sleep(delay)
                continue

            if not (200 <= status_code < 300):
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                raise PaymosApiError(
                    status_code,
                    raw_text,
                    resp_headers,
                    secrets=self._secrets(),
                )

            response_text: str | None = None
            try:
                response_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                response_text = None
            if response_text is None:
                raise PaymosError("Paymos API returned invalid UTF-8 response.")

            if not response_text or not response_text.strip():
                return {}

            parsed_json: Any = None
            json_ok = True
            try:
                parsed_json = json.loads(response_text, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError, RecursionError):
                json_ok = False
            if not json_ok:
                raise PaymosError("Paymos API returned invalid JSON.")
            return parsed_json

        raise AssertionError("unreachable")  # pragma: no cover

    # -----------------------------------------------------------------------
    # Payment-key (pk_*) operations
    # -----------------------------------------------------------------------

    def create_invoice(
        self,
        *,
        amount: str,
        currency: str,
        external_order_id: str,
        project_id: str | None = None,
        network: str | None = None,
        customer_fee_percent: int | None = None,
        client_id: str | None = None,
        products: Sequence[InvoiceProductInput | Mapping[str, Any]] | None = None,
    ) -> Invoice:
        """Create a hosted Paymos invoice via ``POST /v1/invoices`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "create_invoice")
        self._require_writable("create_invoice")
        resolved_project = project_id if project_id is not None else self.project_id
        if not resolved_project:
            raise PaymosConfigurationError(
                "Parameter 'project_id' is required (pass it per call or configure default project_id on the client)."
            )

        normalized_products: list[Any] | None
        if products is None:
            normalized_products = None
        elif isinstance(products, (str, bytes, bytearray, Mapping)) or not isinstance(
            products, Sequence
        ):
            raise PaymosConfigurationError("products must be a list of product line-item objects.")
        else:
            normalized_products = [
                dict(item) if isinstance(item, Mapping) else item for item in products
            ]

        validated = self._validate_input(
            CreateInvoiceInput,
            {
                "amount": amount,
                "currency": currency,
                "external_order_id": external_order_id,
                "project_id": resolved_project,
                "network": network,
                "customer_fee_percent": customer_fee_percent,
                "client_id": client_id,
                "products": normalized_products,
            },
        )

        body: dict[str, Any] = {
            "project_id": validated.project_id,
            "amount": validated.amount,
            "currency": validated.currency,
            "external_order_id": validated.external_order_id,
        }
        if validated.network is not None:
            body["network"] = validated.network
        if validated.customer_fee_percent is not None:
            body["customer_fee_percent"] = validated.customer_fee_percent
        if validated.client_id is not None:
            body["client_id"] = validated.client_id
        if validated.products is not None:
            body["products"] = [
                item.model_dump(exclude_none=True) for item in validated.products
            ]

        raw = self.request("POST", "/v1/invoices", payload=body)
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for create_invoice.")
        if raw.get("payment_url") is not None:
            validate_payment_url(raw["payment_url"])
        return self._validate_response(Invoice, raw, "create_invoice")

    def get_invoice(self, invoice_id: str) -> Invoice:
        """Fetch an invoice by ID via ``GET /v1/invoices/{id}`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "get_invoice")
        validated = self._validate_input(GetInvoiceInput, {"invoice_id": invoice_id})

        raw = self.request("GET", f"/v1/invoices/{encode_path_segment(validated.invoice_id)}")
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for get_invoice.")
        if raw.get("payment_url") is not None:
            validate_payment_url(raw["payment_url"])
        return self._validate_response(Invoice, raw, "get_invoice")

    def list_invoices(
        self,
        *,
        project_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: str | Sequence[str] | None = None,
        external_order_id: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
    ) -> InvoicePage:
        """List invoices via ``GET /v1/invoices`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "list_invoices")
        status_arg: str | list[str] | None
        if status is None or isinstance(status, str):
            status_arg = status
        elif isinstance(status, (bytes, bytearray, Mapping)) or not isinstance(status, Sequence):
            raise PaymosConfigurationError("status must be a string or a list of status strings.")
        else:
            status_arg = list(status)

        validated = self._validate_input(
            ListInvoicesInput,
            {
                "project_id": project_id,
                "limit": limit,
                "cursor": cursor,
                "status": status_arg,
                "external_order_id": external_order_id,
                "created_from": created_from,
                "created_to": created_to,
            },
        )

        filters = validated.model_dump(exclude_none=True)
        raw = self.request("GET", "/v1/invoices", query=filters)
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for list_invoices.")
        return self._validate_response(InvoicePage, raw, "list_invoices")

    def cancel_invoice(self, invoice_id: str, reason: str) -> Invoice:
        """Cancel an ``awaiting_client`` invoice via ``POST /v1/invoices/{id}/cancel`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "cancel_invoice")
        self._require_writable("cancel_invoice")
        validated = self._validate_input(
            CancelInvoiceInput,
            {"invoice_id": invoice_id, "reason": reason},
        )

        raw = self.request(
            "POST",
            f"/v1/invoices/{encode_path_segment(validated.invoice_id)}/cancel",
            payload={"reason": validated.reason},
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for cancel_invoice.")
        if raw.get("payment_url") is not None:
            validate_payment_url(raw["payment_url"])
        return self._validate_response(Invoice, raw, "cancel_invoice")

    def create_payment_channel(
        self,
        *,
        external_id: str,
        project_id: str | None = None,
    ) -> PaymentChannel:
        """Create (or retrieve idempotently) a payment channel via ``POST /v1/payment-channels``."""
        self._require_scope("payment", "create_payment_channel")
        self._require_writable("create_payment_channel")
        resolved_project = project_id if project_id is not None else self.project_id
        if not resolved_project:
            raise PaymosConfigurationError(
                "Parameter 'project_id' is required (pass it per call or configure default project_id on the client)."
            )

        validated = self._validate_input(
            CreatePaymentChannelInput,
            {"project_id": resolved_project, "external_id": external_id},
        )

        raw = self.request(
            "POST",
            "/v1/payment-channels",
            payload={
                "project_id": validated.project_id,
                "external_id": validated.external_id,
            },
        )
        if not isinstance(raw, dict):
            raise PaymosError(
                "Paymos API returned a non-object response for create_payment_channel."
            )
        return self._validate_response(PaymentChannel, raw, "create_payment_channel")

    def get_payment_channel(self, channel_id: str) -> PaymentChannel:
        """Fetch a payment channel by ID via ``GET /v1/payment-channels/{id}`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "get_payment_channel")
        validated = self._validate_input(GetPaymentChannelInput, {"channel_id": channel_id})

        raw = self.request(
            "GET", f"/v1/payment-channels/{encode_path_segment(validated.channel_id)}"
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for get_payment_channel.")
        return self._validate_response(PaymentChannel, raw, "get_payment_channel")

    def list_payment_channels(
        self,
        *,
        project_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: str | Sequence[str] | None = None,
        external_id: str | None = None,
    ) -> PaymentChannelPage:
        """List payment channels via ``GET /v1/payment-channels`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "list_payment_channels")
        status_arg: str | list[str] | None
        if status is None or isinstance(status, str):
            status_arg = status
        elif isinstance(status, (bytes, bytearray, Mapping)) or not isinstance(status, Sequence):
            raise PaymosConfigurationError("status must be a string or a list of status strings.")
        else:
            status_arg = list(status)

        validated = self._validate_input(
            ListPaymentChannelsInput,
            {
                "project_id": project_id,
                "limit": limit,
                "cursor": cursor,
                "status": status_arg,
                "external_id": external_id,
            },
        )

        filters = validated.model_dump(exclude_none=True)
        raw = self.request("GET", "/v1/payment-channels", query=filters)
        if not isinstance(raw, dict):
            raise PaymosError(
                "Paymos API returned a non-object response for list_payment_channels."
            )
        return self._validate_response(PaymentChannelPage, raw, "list_payment_channels")

    def create_refund(
        self,
        *,
        invoice_id: str,
        mode: Literal["full", "overpayment"],
        external_order_id: str,
    ) -> Refund:
        """Create a server-calculated refund via ``POST /v1/refunds`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "create_refund")
        self._require_writable("create_refund")
        validated = self._validate_input(
            CreateRefundInput,
            {
                "invoice_id": invoice_id,
                "mode": mode,
                "external_order_id": external_order_id,
            },
        )

        raw = self.request(
            "POST",
            "/v1/refunds",
            payload={
                "invoice_id": validated.invoice_id,
                "mode": validated.mode,
                "external_order_id": validated.external_order_id,
            },
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for create_refund.")
        return self._validate_response(Refund, raw, "create_refund")

    def get_refund(self, refund_id: str) -> Refund:
        """Fetch a refund by ID via ``GET /v1/refunds/{id}`` (Payment key ``pk_*``)."""
        self._require_scope("payment", "get_refund")
        validated = self._validate_input(GetRefundInput, {"refund_id": refund_id})

        raw = self.request("GET", f"/v1/refunds/{encode_path_segment(validated.refund_id)}")
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for get_refund.")
        return self._validate_response(Refund, raw, "get_refund")

    def list_refunds(
        self,
        *,
        invoice_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: str | Sequence[str] | None = None,
        created_from: str | None = None,
        created_to: str | None = None,
    ) -> RefundPage:
        """List refunds via ``GET /v1/refunds`` (Payment key ``pk_*``).

        Note: ``created_from`` (inclusive) and ``created_to`` (exclusive) use RFC 3339
        timestamps with timezone offsets (e.g. ``'2026-01-01T00:00:00Z'``).
        """
        self._require_scope("payment", "list_refunds")
        status_arg: str | list[str] | None
        if status is None or isinstance(status, str):
            status_arg = status
        elif isinstance(status, (bytes, bytearray, Mapping)) or not isinstance(status, Sequence):
            raise PaymosConfigurationError("status must be a string or a list of status strings.")
        else:
            status_arg = list(status)

        validated = self._validate_input(
            ListRefundsInput,
            {
                "invoice_id": invoice_id,
                "limit": limit,
                "cursor": cursor,
                "status": status_arg,
                "created_from": created_from,
                "created_to": created_to,
            },
        )

        filters = validated.model_dump(exclude_none=True)
        raw = self.request("GET", "/v1/refunds", query=filters)
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for list_refunds.")
        return self._validate_response(RefundPage, raw, "list_refunds")

    # -----------------------------------------------------------------------
    # Payout-key (rk_*) operations
    # -----------------------------------------------------------------------

    def get_balances(self) -> list[Balance]:
        """Retrieve unified available merchant balances via ``GET /v1/balances`` (Payout key ``rk_*``)."""
        self._require_scope("payout", "get_balances")
        raw = self.request("GET", "/v1/balances")
        if isinstance(raw, list):
            return [self._validate_response(Balance, item, "get_balances") for item in raw]
        if isinstance(raw, Mapping) and isinstance(raw.get("balances"), list):
            return [
                self._validate_response(Balance, item, "get_balances") for item in raw["balances"]
            ]
        raise PaymosError("Paymos API returned an unexpected response shape for get_balances.")

    def create_withdrawal(
        self,
        *,
        destination_address: str,
        network: str,
        currency: str,
        amount: str,
        external_order_id: str,
    ) -> Withdrawal:
        """Create a single-recipient withdrawal via ``POST /v1/withdrawals`` (Payout key ``rk_*``)."""
        self._require_scope("payout", "create_withdrawal")
        self._require_writable("create_withdrawal")
        validated = self._validate_input(
            CreateWithdrawalInput,
            {
                "destination_address": destination_address,
                "network": network,
                "currency": currency,
                "amount": amount,
                "external_order_id": external_order_id,
            },
        )

        raw = self.request(
            "POST",
            "/v1/withdrawals",
            payload={
                "destination_address": validated.destination_address,
                "network": validated.network,
                "currency": validated.currency,
                "amount": validated.amount,
                "external_order_id": validated.external_order_id,
            },
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for create_withdrawal.")
        return self._validate_response(Withdrawal, raw, "create_withdrawal")

    def get_withdrawal(self, withdrawal_id: str) -> Withdrawal:
        """Fetch a withdrawal by ID via ``GET /v1/withdrawals/{id}`` (Payout key ``rk_*``)."""
        self._require_scope("payout", "get_withdrawal")
        validated = self._validate_input(GetWithdrawalInput, {"withdrawal_id": withdrawal_id})

        raw = self.request(
            "GET", f"/v1/withdrawals/{encode_path_segment(validated.withdrawal_id)}"
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for get_withdrawal.")
        return self._validate_response(Withdrawal, raw, "get_withdrawal")

    def list_withdrawals(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        status: str | Sequence[str] | None = None,
        external_order_id: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
    ) -> WithdrawalPage:
        """List withdrawals via ``GET /v1/withdrawals`` (Payout key ``rk_*``)."""
        self._require_scope("payout", "list_withdrawals")
        status_arg: str | list[str] | None
        if status is None or isinstance(status, str):
            status_arg = status
        elif isinstance(status, (bytes, bytearray, Mapping)) or not isinstance(status, Sequence):
            raise PaymosConfigurationError("status must be a string or a list of status strings.")
        else:
            status_arg = list(status)

        validated = self._validate_input(
            ListWithdrawalsInput,
            {
                "limit": limit,
                "cursor": cursor,
                "status": status_arg,
                "external_order_id": external_order_id,
                "created_from": created_from,
                "created_to": created_to,
            },
        )

        filters = validated.model_dump(exclude_none=True)
        raw = self.request("GET", "/v1/withdrawals", query=filters)
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for list_withdrawals.")
        return self._validate_response(WithdrawalPage, raw, "list_withdrawals")

    def cancel_withdrawal(self, withdrawal_id: str, reason: str) -> Withdrawal:
        """Cancel a withdrawal via ``POST /v1/withdrawals/{id}/cancel`` (Payout key ``rk_*``)."""
        self._require_scope("payout", "cancel_withdrawal")
        self._require_writable("cancel_withdrawal")
        validated = self._validate_input(
            CancelWithdrawalInput,
            {"withdrawal_id": withdrawal_id, "reason": reason},
        )

        raw = self.request(
            "POST",
            f"/v1/withdrawals/{encode_path_segment(validated.withdrawal_id)}/cancel",
            payload={"reason": validated.reason},
        )
        if not isinstance(raw, dict):
            raise PaymosError("Paymos API returned a non-object response for cancel_withdrawal.")
        return self._validate_response(Withdrawal, raw, "cancel_withdrawal")
