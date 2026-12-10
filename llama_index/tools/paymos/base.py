"""LlamaIndex BaseToolSpec integration for the Paymos Merchant API (/v1/*)."""

import math
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal, Self

import httpx
from llama_index.core.tools.tool_spec.base import SPEC_FUNCTION_TYPE, BaseToolSpec
from pydantic import ValidationError

from .client import PaymosClient, _validate_secret_environment_parity, detect_key_scope
from .constants import (
    DEFAULT_BASE_DELAY_SECONDS,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_WEBHOOK_TOLERANCE_SECONDS,
    MAX_WEBHOOK_TOLERANCE_SECONDS,
    MIN_WEBHOOK_TOLERANCE_SECONDS,
    REDACTED,
    USER_AGENT,
)
from .models import format_validation_error
from .signing import (
    PaymosApiError,
    PaymosConfigurationError,
    PaymosError,
    PaymosScopeError,
    mask_api_key,
    normalize_base_url,
    redact_secrets,
    redact_value,
    validate_api_key,
    validate_api_secret,
    validate_user_agent,
    verify_webhook_signature_detailed,
)

PAYMENT_READ_TOOLS: tuple[str, ...] = (
    "get_invoice",
    "list_invoices",
    "get_payment_channel",
    "list_payment_channels",
    "get_refund",
    "list_refunds",
)

PAYMENT_WRITE_TOOLS: tuple[str, ...] = (
    "create_invoice",
    "cancel_invoice",
    "create_payment_channel",
    "create_refund",
)

PAYOUT_READ_TOOLS: tuple[str, ...] = (
    "get_balances",
    "get_withdrawal",
    "list_withdrawals",
)

OFFLINE_TOOLS: tuple[str, ...] = ("verify_webhook_signature",)

ALL_SPEC_FUNCTIONS: tuple[str, ...] = (
    "create_invoice",
    "get_invoice",
    "list_invoices",
    "cancel_invoice",
    "create_payment_channel",
    "get_payment_channel",
    "list_payment_channels",
    "create_refund",
    "get_refund",
    "list_refunds",
    "get_balances",
    "get_withdrawal",
    "list_withdrawals",
    "verify_webhook_signature",
)

_PATH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$", re.ASCII)
_SANDBOX_PAYMENT_PREFIX: str = "pk_" + "test_"
_SANDBOX_PAYOUT_PREFIX: str = "rk_" + "test_"


def _parse_bool_env(raw: str | None, name: str, *, default: bool = False) -> bool:
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes"):
        return True
    if lowered in ("0", "false", "no"):
        return False
    raise PaymosConfigurationError(
        f"{name} must be a boolean value ('true'/'false' or '1'/'0')."
    )


def _format_tool_error(exc: Exception, secrets: tuple[str, ...]) -> dict[str, Any]:
    """Convert any tool failure into a redacted, agent-safe error dictionary."""
    if isinstance(exc, PaymosApiError):
        return redact_value(exc.to_safe_dict(), secrets)
    if isinstance(exc, PaymosScopeError):
        return {
            "ok": False,
            "code": "key_scope_mismatch",
            "detail": redact_secrets(str(exc), secrets),
        }
    if isinstance(exc, ValidationError):
        return {
            "ok": False,
            "code": "validation_error",
            "detail": format_validation_error(exc, secrets),
        }
    if isinstance(exc, (PaymosConfigurationError, ValueError)):
        return {
            "ok": False,
            "code": "validation_error",
            "detail": redact_secrets(str(exc), secrets),
        }
    if isinstance(exc, PaymosError):
        return {
            "ok": False,
            "code": "paymos_error",
            "detail": redact_secrets(str(exc), secrets),
        }
    return {
        "ok": False,
        "code": "internal_error",
        "detail": "An unexpected error occurred while processing the Paymos tool call.",
    }


class PaymosToolSpec(BaseToolSpec):
    """LlamaIndex ``BaseToolSpec`` exposing key-scoped Paymos Merchant API v1 tools.

    Supports least-privilege operational modes:
    - **Offline webhook verification only:** Pass ``webhook_secret=...`` with no API keys
      to expose only ``verify_webhook_signature`` verified against the configured secret,
      tolerance window, and trusted host clock (never overridable by LLM tool inputs).
    - **Payment tools (``pk_live_*`` / ``pk_test_*``):** Exposes invoice, payment channel,
      and refund-read tools. Money-moving ``create_refund`` is **disabled by default** and
      requires explicit opt-in via ``enable_refunds=True`` (with ``confirm_refund=True``
      required by default via ``require_refund_confirm=True``). Set ``read_only=True`` to
      restrict to read-only inspection tools.
    - **Opt-in Payout read tools (``rk_live_*`` / ``rk_test_*``):** Pass ``payout_api_key`` +
      ``payout_api_secret`` (or ``payout_client``) to expose ``get_balances``,
      ``get_withdrawal``, and ``list_withdrawals``.

    Use as a context manager to close internally created :class:`PaymosClient` pools cleanly
    without closing caller-owned client instances:

    ```python
    from llama_index.tools.paymos import PaymosToolSpec

    with PaymosToolSpec.from_env() as spec:
        tools = spec.to_tool_list()
    ```
    """

    spec_functions: list[SPEC_FUNCTION_TYPE] = list(ALL_SPEC_FUNCTIONS)

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        *,
        project_id: str | None = None,
        payout_api_key: str | None = None,
        payout_api_secret: str | None = None,
        webhook_secret: str | None = None,
        webhook_tolerance_seconds: int = DEFAULT_WEBHOOK_TOLERANCE_SECONDS,
        payment_client: PaymosClient | None = None,
        payout_client: PaymosClient | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        read_only: bool = False,
        enable_refunds: bool = False,
        require_refund_confirm: bool = True,
        require_cancel_confirm: bool = False,
        user_agent: str = USER_AGENT,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        # ------------------------------------------------------------------
        # Pre-validate ALL parameters and key scopes BEFORE creating clients
        # ------------------------------------------------------------------
        if not isinstance(read_only, bool):
            raise PaymosConfigurationError("read_only must be a boolean.")
        if not isinstance(enable_refunds, bool):
            raise PaymosConfigurationError("enable_refunds must be a boolean.")
        if not isinstance(require_refund_confirm, bool):
            raise PaymosConfigurationError("require_refund_confirm must be a boolean.")
        if not isinstance(require_cancel_confirm, bool):
            raise PaymosConfigurationError("require_cancel_confirm must be a boolean.")

        if (
            isinstance(webhook_tolerance_seconds, bool)
            or not isinstance(webhook_tolerance_seconds, int)
            or webhook_tolerance_seconds < MIN_WEBHOOK_TOLERANCE_SECONDS
            or webhook_tolerance_seconds > MAX_WEBHOOK_TOLERANCE_SECONDS
        ):
            raise PaymosConfigurationError(
                f"webhook_tolerance_seconds must be an integer between "
                f"{MIN_WEBHOOK_TOLERANCE_SECONDS} and {MAX_WEBHOOK_TOLERANCE_SECONDS}."
            )

        if project_id is None:
            clean_project_id: str | None = None
        else:
            if not isinstance(project_id, str) or not _PATH_ID_RE.fullmatch(project_id):
                raise PaymosConfigurationError(
                    "project_id must match ^[A-Za-z0-9_-]{1,128}$."
                )
            clean_project_id = project_id

        if webhook_secret is None:
            clean_webhook_secret: str | None = None
        else:
            if not isinstance(webhook_secret, str) or not webhook_secret.strip():
                raise PaymosConfigurationError("webhook_secret must be a non-empty string.")
            utf8_ok = True
            try:
                webhook_secret.encode("utf-8")
            except UnicodeEncodeError:
                utf8_ok = False
            if not utf8_ok:
                raise PaymosConfigurationError("webhook_secret must be valid UTF-8.") from None
            clean_webhook_secret = webhook_secret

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

        normalize_base_url(base_url)
        ua_err: str | None = None
        try:
            validate_user_agent(user_agent)
        except ValueError as exc:
            ua_err = redact_secrets(str(exc))
        if ua_err is not None:
            raise PaymosConfigurationError(ua_err)

        create_payment_client = False
        payment_is_sandbox: bool | None = None
        if payment_client is not None:
            if not isinstance(payment_client, PaymosClient):
                raise PaymosConfigurationError("payment_client must be a PaymosClient instance.")
            if api_key is not None or api_secret is not None:
                raise PaymosConfigurationError(
                    "Pass either payment_client or api_key/api_secret, not both."
                )
            if payment_client.key_scope != "payment":
                raise PaymosScopeError(
                    "payment_client must use a Paymos Payment API key (pk_*)."
                )
            payment_is_sandbox = payment_client.is_sandbox
        elif api_key is not None or api_secret is not None:
            if not api_key or not api_secret:
                raise PaymosConfigurationError(
                    "Both api_key and api_secret are required when configuring Payment tools."
                )
            pay_cred_err: str | None = None
            raw_pay_secrets = tuple(s for s in (api_key, api_secret) if isinstance(s, str) and s)
            clean_pay_key = ""
            clean_pay_secret = ""
            try:
                clean_pay_key = validate_api_key(api_key)
                clean_pay_secret = validate_api_secret(api_secret)
            except ValueError as exc:
                pay_cred_err = redact_secrets(str(exc), raw_pay_secrets)
            if pay_cred_err is not None:
                raise PaymosConfigurationError(pay_cred_err)
            if detect_key_scope(clean_pay_key) != "payment":
                raise PaymosScopeError(
                    "Payment tools require a Paymos Payment API key (pk_*), not a Payout key."
                )
            _validate_secret_environment_parity(clean_pay_key, clean_pay_secret)
            payment_is_sandbox = clean_pay_key.startswith(_SANDBOX_PAYMENT_PREFIX)
            create_payment_client = True

        create_payout_client = False
        payout_is_sandbox: bool | None = None
        if payout_client is not None:
            if not isinstance(payout_client, PaymosClient):
                raise PaymosConfigurationError("payout_client must be a PaymosClient instance.")
            if payout_api_key is not None or payout_api_secret is not None:
                raise PaymosConfigurationError(
                    "Pass either payout_client or payout_api_key/payout_api_secret, not both."
                )
            if payout_client.key_scope != "payout":
                raise PaymosScopeError(
                    "payout_client must use a Paymos Payout API key (rk_*)."
                )
            payout_is_sandbox = payout_client.is_sandbox
        elif payout_api_key is not None or payout_api_secret is not None:
            if not payout_api_key or not payout_api_secret:
                raise PaymosConfigurationError(
                    "Both payout_api_key and payout_api_secret are required when configuring Payout tools."
                )
            out_cred_err: str | None = None
            raw_out_secrets = tuple(
                s for s in (payout_api_key, payout_api_secret) if isinstance(s, str) and s
            )
            clean_payout_key = ""
            clean_payout_secret = ""
            try:
                clean_payout_key = validate_api_key(payout_api_key)
                clean_payout_secret = validate_api_secret(payout_api_secret)
            except ValueError as exc:
                out_cred_err = redact_secrets(str(exc), raw_out_secrets)
            if out_cred_err is not None:
                raise PaymosConfigurationError(out_cred_err)
            if detect_key_scope(clean_payout_key) != "payout":
                raise PaymosScopeError(
                    "Payout tools require a Paymos Payout API key (rk_*), not a Payment key."
                )
            _validate_secret_environment_parity(clean_payout_key, clean_payout_secret)
            payout_is_sandbox = clean_payout_key.startswith(_SANDBOX_PAYOUT_PREFIX)
            create_payout_client = True

        if (
            payment_is_sandbox is not None
            and payout_is_sandbox is not None
            and payment_is_sandbox != payout_is_sandbox
        ):
            raise PaymosConfigurationError(
                "Payment and Payout credentials must use the same Paymos environment "
                "(both Sandbox *_test_* or both Production *_live_*)."
            )

        # ------------------------------------------------------------------
        # Instantiate internally owned clients only after validation passes
        # ------------------------------------------------------------------
        self._default_project_id: str | None = clean_project_id
        self._webhook_secret: str | None = clean_webhook_secret
        self._webhook_tolerance_seconds: int = webhook_tolerance_seconds
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._read_only: bool = read_only
        self._enable_refunds: bool = enable_refunds
        self._require_refund_confirm: bool = require_refund_confirm
        self._require_cancel_confirm: bool = require_cancel_confirm
        self._owned_clients: list[PaymosClient] = []
        self._payment_client: PaymosClient | None = None
        self._payout_client: PaymosClient | None = None
        self._enter_count: int = 0

        if payment_client is not None:
            self._payment_client = payment_client
            if self._default_project_id is None and payment_client.project_id is not None:
                self._default_project_id = payment_client.project_id
        elif create_payment_client:
            assert api_key is not None and api_secret is not None
            pay_client = PaymosClient(
                api_key=api_key,
                api_secret=api_secret,
                project_id=clean_project_id,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                base_delay_seconds=base_delay_seconds,
                max_response_bytes=max_response_bytes,
                read_only=read_only,
                user_agent=user_agent,
                transport=transport,
                clock=clock,
                sleep=sleep,
            )
            self._payment_client = pay_client
            self._owned_clients.append(pay_client)

        if payout_client is not None:
            self._payout_client = payout_client
        elif create_payout_client:
            assert payout_api_key is not None and payout_api_secret is not None
            out_client = PaymosClient(
                api_key=payout_api_key,
                api_secret=payout_api_secret,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                base_delay_seconds=base_delay_seconds,
                max_response_bytes=max_response_bytes,
                read_only=True,
                user_agent=user_agent,
                transport=transport,
                clock=clock,
                sleep=sleep,
            )
            self._payout_client = out_client
            self._owned_clients.append(out_client)

        self._secret_values: tuple[str, ...] = tuple(
            dict.fromkeys(
                s
                for s in (
                    api_key,
                    api_secret,
                    payout_api_key,
                    payout_api_secret,
                    clean_webhook_secret,
                    *(self._payment_client._secrets() if self._payment_client is not None else ()),
                    *(self._payout_client._secrets() if self._payout_client is not None else ()),
                )
                if isinstance(s, str) and s
            )
        )

        # Build the exact active tool list for this instance's configured scopes & mode.
        active_functions: list[SPEC_FUNCTION_TYPE] = []
        if self._payment_client is not None:
            if not self.read_only:
                active_functions.extend(
                    [
                        "create_invoice",
                        "get_invoice",
                        "list_invoices",
                        "cancel_invoice",
                        "create_payment_channel",
                        "get_payment_channel",
                        "list_payment_channels",
                    ]
                )
                if self._enable_refunds:
                    active_functions.append("create_refund")
                active_functions.extend(["get_refund", "list_refunds"])
            else:
                active_functions.extend(PAYMENT_READ_TOOLS)
        if self._payout_client is not None:
            active_functions.extend(PAYOUT_READ_TOOLS)
        if self._webhook_secret is not None:
            active_functions.extend(OFFLINE_TOOLS)
        self.spec_functions = active_functions

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        read_only: bool = False,
        enable_refunds: bool | None = None,
        require_refund_confirm: bool = True,
        require_cancel_confirm: bool = False,
        webhook_tolerance_seconds: int | None = None,
        user_agent: str = USER_AGENT,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> Self:
        """Construct a :class:`PaymosToolSpec` from standard Paymos environment variables.

        Reads:
        - ``PAYMOS_API_KEY`` (``pk_*``) & ``PAYMOS_API_SECRET`` (``sk_*``)
        - ``PAYMOS_PROJECT_ID`` (optional default ``prj_*``)
        - ``PAYMOS_BASE_URL`` (optional, defaults to ``https://api.paymos.io``)
        - ``PAYMOS_PAYOUT_API_KEY`` (optional opt-in ``rk_*``) & ``PAYMOS_PAYOUT_API_SECRET`` (``sk_*``)
        - ``PAYMOS_WEBHOOK_SECRET`` (optional ``whsec_*`` for offline webhook verification)
        - ``PAYMOS_WEBHOOK_TOLERANCE_SECONDS`` (optional integer 0..86400, default 300)
        - ``PAYMOS_ENABLE_REFUNDS`` (optional boolean opt-in for money-moving ``create_refund``, default false)

        Fails closed on half-configured credential pairs or when no credentials/webhook secret are present.
        """
        source = os.environ if env is None else env

        def _get(name: str) -> str | None:
            raw = source.get(name)
            if raw is None:
                return None
            stripped = raw.strip()
            return stripped if stripped else None

        api_key = _get("PAYMOS_API_KEY")
        api_secret = _get("PAYMOS_API_SECRET")
        project_id = _get("PAYMOS_PROJECT_ID")
        payout_api_key = _get("PAYMOS_PAYOUT_API_KEY")
        payout_api_secret = _get("PAYMOS_PAYOUT_API_SECRET")
        webhook_secret = _get("PAYMOS_WEBHOOK_SECRET")
        resolved_base_url = (
            base_url if base_url is not None else (_get("PAYMOS_BASE_URL") or DEFAULT_BASE_URL)
        )

        if enable_refunds is not None:
            resolved_enable_refunds = enable_refunds
        else:
            resolved_enable_refunds = _parse_bool_env(
                _get("PAYMOS_ENABLE_REFUNDS"), "PAYMOS_ENABLE_REFUNDS", default=False
            )

        if webhook_tolerance_seconds is not None:
            resolved_tolerance = webhook_tolerance_seconds
        else:
            raw_tol = _get("PAYMOS_WEBHOOK_TOLERANCE_SECONDS")
            if raw_tol is None:
                resolved_tolerance = DEFAULT_WEBHOOK_TOLERANCE_SECONDS
            else:
                if not raw_tol.isascii() or not raw_tol.isdigit():
                    raise PaymosConfigurationError(
                        "PAYMOS_WEBHOOK_TOLERANCE_SECONDS must be a non-negative integer."
                    )
                resolved_tolerance = int(raw_tol)

        if (api_key is None) != (api_secret is None):
            raise PaymosConfigurationError(
                "Both PAYMOS_API_KEY (pk_*) and PAYMOS_API_SECRET (sk_*) must be set together."
            )
        if (payout_api_key is None) != (payout_api_secret is None):
            raise PaymosConfigurationError(
                "Both PAYMOS_PAYOUT_API_KEY (rk_*) and PAYMOS_PAYOUT_API_SECRET (sk_*) must be set together."
            )
        if api_key is None and payout_api_key is None and webhook_secret is None:
            raise PaymosConfigurationError(
                "Configure PAYMOS_API_KEY/PAYMOS_API_SECRET, PAYMOS_PAYOUT_API_KEY/PAYMOS_PAYOUT_API_SECRET, "
                "or PAYMOS_WEBHOOK_SECRET."
            )

        return cls(
            api_key=api_key,
            api_secret=api_secret,
            project_id=project_id,
            payout_api_key=payout_api_key,
            payout_api_secret=payout_api_secret,
            webhook_secret=webhook_secret,
            webhook_tolerance_seconds=resolved_tolerance,
            base_url=resolved_base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            base_delay_seconds=base_delay_seconds,
            max_response_bytes=max_response_bytes,
            read_only=read_only,
            enable_refunds=resolved_enable_refunds,
            require_refund_confirm=require_refund_confirm,
            require_cancel_confirm=require_cancel_confirm,
            user_agent=user_agent,
            transport=transport,
            clock=clock,
            sleep=sleep,
        )

    def __repr__(self) -> str:
        payment_key = (
            mask_api_key(self._payment_client._api_key)
            if self._payment_client is not None
            else None
        )
        payout_key = (
            mask_api_key(self._payout_client._api_key)
            if self._payout_client is not None
            else None
        )
        return (
            f"PaymosToolSpec("
            f"project_id={self._default_project_id!r}, "
            f"read_only={self.read_only!r}, "
            f"enable_refunds={self.refunds_enabled!r}, "
            f"payment_key={payment_key!r}, "
            f"payout_key={payout_key!r}, "
            f"webhook_secret_configured={self._webhook_secret is not None!r}, "
            f"secrets={REDACTED!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def __enter__(self) -> Self:
        self._enter_count += 1
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._enter_count > 0:
            self._enter_count -= 1
        if self._enter_count == 0:
            self.close()

    def close(self) -> None:
        """Close all internally created :class:`PaymosClient` instances.

        Caller-owned ``payment_client`` and ``payout_client`` instances are never closed.
        """
        for client in self._owned_clients:
            client.close()

    @property
    def payment_client(self) -> PaymosClient | None:
        """The configured Payment-scoped (``pk_*``) client, if any."""
        return self._payment_client

    @property
    def payout_client(self) -> PaymosClient | None:
        """The configured Payout-scoped (``rk_*``) client, if opt-in payout tools are enabled."""
        return self._payout_client

    @property
    def default_project_id(self) -> str | None:
        """The default Paymos ``project_id`` applied when omitted in tool calls."""
        return self._default_project_id

    @property
    def read_only(self) -> bool:
        """Return ``True`` when mutating tools are disabled on this spec or its payment client."""
        return self._read_only or (
            self._payment_client is not None and self._payment_client.read_only
        )

    @property
    def refunds_enabled(self) -> bool:
        """Return ``True`` when opt-in ``create_refund`` is enabled and the spec is writable."""
        return self._enable_refunds and not self.read_only

    @property
    def payout_tools_enabled(self) -> bool:
        """Return ``True`` when opt-in Payout read tools are enabled."""
        return self._payout_client is not None

    @property
    def webhook_tolerance_seconds(self) -> int:
        """Configured replay-window tolerance in seconds for ``verify_webhook_signature``."""
        return self._webhook_tolerance_seconds

    def _safe_return(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Recursively redact configured secrets from every tool output dict (defense in depth)."""
        redacted: dict[str, Any] = redact_value(payload, self._secret_values)
        return redacted

    def _require_payment_client(self) -> PaymosClient | dict[str, Any]:
        if self._payment_client is None:
            return {
                "ok": False,
                "code": "not_configured",
                "detail": "Payment tools require a Paymos Payment API key (pk_*) and secret.",
            }
        return self._payment_client

    def _require_payout_client(self) -> PaymosClient | dict[str, Any]:
        if self._payout_client is None:
            return {
                "ok": False,
                "code": "not_configured",
                "detail": "Payout tools require an opt-in Paymos Payout API key (rk_*) and secret.",
            }
        return self._payout_client

    def _check_writable(self, operation: str, client: PaymosClient) -> dict[str, Any] | None:
        if self.read_only or client.read_only:
            return {
                "ok": False,
                "code": "read_only_mode",
                "detail": f"PaymosToolSpec is in read_only mode; mutating operation '{operation}' is disabled.",
            }
        return None

    # -----------------------------------------------------------------------
    # Invoice tools (Payment key pk_*)
    # -----------------------------------------------------------------------

    def create_invoice(
        self,
        amount: str,
        currency: str,
        external_order_id: str,
        project_id: str | None = None,
        network: str | None = None,
        customer_fee_percent: int | None = None,
        client_id: str | None = None,
        products: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a hosted Paymos crypto checkout invoice (POST /v1/invoices).

        Accepts 4 stablecoins (USDT, USDC, USD1, DAI) and 1 gold-backed asset (XAUT)
        across 13 deposit networks, or prices invoices in 45 fiat currencies (omit
        ``network`` when pricing in fiat). ``external_order_id`` provides per-project
        idempotency and must not start with ``wgt_``.

        Args:
            amount: Strictly positive decimal amount string (e.g. '49.00').
            currency: Currency code (USDT, USDC, USD1, DAI, XAUT, or 45 fiat codes such as USD, EUR).
            external_order_id: Unique merchant order ID (1 to 128 UTF-16 code units, not starting with 'wgt_').
            project_id: Paymos project ID (e.g. 'prj_...'). Uses the configured default when omitted.
            network: Optional deposit network for crypto invoices (TRC20/TRON, ERC20/ETH, BEP20/BSC,
                POLYGON, ARBITRUM, OPTIMISM, BASE, AVAX/AVALANCHE, SOL/SOLANA, TON, NEAR, SUI, PLASMA).
                Omit for fiat-priced invoices.
            customer_fee_percent: Optional percentage (0 to 100) of the Paymos processing fee passed to the payer.
            client_id: Optional merchant customer identifier (up to 200 UTF-16 code units).
            products: Optional list of 1 to 50 line items ({title, quantity, unit_amount, description?}).
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        blocked = self._check_writable("create_invoice", client)
        if blocked is not None:
            return blocked
        try:
            invoice = client.create_invoice(
                amount=amount,
                currency=currency,
                external_order_id=external_order_id,
                project_id=project_id if project_id is not None else self._default_project_id,
                network=network,
                customer_fee_percent=customer_fee_percent,
                client_id=client_id,
                products=products,
            )
            return self._safe_return({"ok": True, "invoice": invoice.model_dump(exclude_none=True)})
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def get_invoice(self, invoice_id: str) -> dict[str, Any]:
        """Fetch a single Paymos invoice by ID (GET /v1/invoices/{id}).

        Args:
            invoice_id: Paymos invoice identifier (e.g. 'inv_...').
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            invoice = client.get_invoice(invoice_id)
            return self._safe_return({"ok": True, "invoice": invoice.model_dump(exclude_none=True)})
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def list_invoices(
        self,
        project_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: list[str] | None = None,
        external_order_id: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
    ) -> dict[str, Any]:
        """List Paymos invoices with optional cursor pagination and filters (GET /v1/invoices).

        Args:
            project_id: Optional Paymos project ID filter.
            limit: Optional page size between 1 and 100.
            cursor: Optional pagination cursor returned by a previous page.
            status: Optional list of invoice statuses (awaiting_client, awaiting_payment,
                confirming, underpaid_waiting, paid, paid_over, underpaid, expired, cancelled).
            external_order_id: Optional merchant external order ID filter.
            created_from: Optional lower bound creation Unix timestamp in seconds.
            created_to: Optional upper bound creation Unix timestamp in seconds.
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            page = client.list_invoices(
                project_id=project_id,
                limit=limit,
                cursor=cursor,
                status=status,
                external_order_id=external_order_id,
                created_from=created_from,
                created_to=created_to,
            )
            return self._safe_return(
                {
                    "ok": True,
                    "items": [item.model_dump(exclude_none=True) for item in page.items],
                    "next_cursor": page.next_cursor,
                }
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def cancel_invoice(
        self,
        invoice_id: str,
        reason: str,
        confirm_cancel: bool = False,
    ) -> dict[str, Any]:
        """Cancel a Paymos invoice in ``awaiting_client`` status (POST /v1/invoices/{id}/cancel).

        Only invoices in the ``awaiting_client`` status (before payment asset/network confirmation)
        can be cancelled. Attempting to cancel an invoice in any other status returns HTTP 409
        (``invoice_cannot_be_cancelled``).

        Args:
            invoice_id: Paymos invoice identifier to cancel.
            reason: Mandatory cancellation reason (1 to 500 UTF-16 code units).
            confirm_cancel: Must be True when the tool spec is configured with require_cancel_confirm=True.
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        blocked = self._check_writable("cancel_invoice", client)
        if blocked is not None:
            return blocked
        if not isinstance(confirm_cancel, bool):
            return {
                "ok": False,
                "code": "validation_error",
                "detail": "confirm_cancel must be a boolean.",
            }
        if self._require_cancel_confirm and not confirm_cancel:
            return {
                "ok": False,
                "code": "confirmation_required",
                "detail": "Invoice cancellation requires confirm_cancel=True.",
            }
        try:
            invoice = client.cancel_invoice(invoice_id, reason)
            return self._safe_return({"ok": True, "invoice": invoice.model_dump(exclude_none=True)})
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    # -----------------------------------------------------------------------
    # Payment channel tools (Payment key pk_*)
    # -----------------------------------------------------------------------

    def create_payment_channel(
        self,
        external_id: str,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or idempotently retrieve a permanent multi-network customer deposit channel (POST /v1/payment-channels).

        Repeating the same ``(project_id, external_id)`` returns the existing channel (HTTP 200)
        instead of creating a duplicate (HTTP 201).

        Args:
            external_id: Stable merchant customer identifier (1 to 128 UTF-16 code units).
            project_id: Paymos project ID (e.g. 'prj_...'). Uses the configured default when omitted.
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        blocked = self._check_writable("create_payment_channel", client)
        if blocked is not None:
            return blocked
        try:
            channel = client.create_payment_channel(
                external_id=external_id,
                project_id=project_id if project_id is not None else self._default_project_id,
            )
            return self._safe_return(
                {"ok": True, "payment_channel": channel.model_dump(exclude_none=True)}
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def get_payment_channel(self, channel_id: str) -> dict[str, Any]:
        """Fetch a permanent Paymos payment channel by ID (GET /v1/payment-channels/{id}).

        Returns per-network deposit addresses and live ``minimum_deposit`` thresholds for each
        accepted token.

        Args:
            channel_id: Paymos payment channel identifier (e.g. 'pch_...').
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            channel = client.get_payment_channel(channel_id)
            return self._safe_return(
                {"ok": True, "payment_channel": channel.model_dump(exclude_none=True)}
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def list_payment_channels(
        self,
        project_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: list[str] | None = None,
        external_id: str | None = None,
    ) -> dict[str, Any]:
        """List permanent Paymos payment channels (GET /v1/payment-channels).

        Args:
            project_id: Optional Paymos project ID filter.
            limit: Optional page size between 1 and 100.
            cursor: Optional pagination cursor returned by a previous page.
            status: Optional list of channel statuses ('active', 'blocked', 'provisioning').
            external_id: Optional customer external identifier filter.
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            page = client.list_payment_channels(
                project_id=project_id,
                limit=limit,
                cursor=cursor,
                status=status,
                external_id=external_id,
            )
            return self._safe_return(
                {
                    "ok": True,
                    "items": [item.model_dump(exclude_none=True) for item in page.items],
                    "next_cursor": page.next_cursor,
                }
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    # -----------------------------------------------------------------------
    # Refund tools (Payment key pk_*; create_refund strictly opt-in)
    # -----------------------------------------------------------------------

    def create_refund(
        self,
        invoice_id: str,
        mode: Literal["full", "overpayment"],
        external_order_id: str,
        confirm_refund: bool = False,
    ) -> dict[str, Any]:
        """Create a server-calculated Paymos invoice refund (POST /v1/refunds).

        Moves merchant funds on-chain. Strictly opt-in via ``enable_refunds=True`` on
        ``PaymosToolSpec`` and requires ``confirm_refund=True`` by default.
        Refund amount, asset, network, and recipient address (the sender of the first
        saved deposit on the invoice) are calculated strictly by Paymos.

        Args:
            invoice_id: Paymos invoice identifier to refund.
            mode: Server-calculated refund mode: 'full' or 'overpayment'.
            external_order_id: Unique merchant refund identifier for idempotency (1 to 200 UTF-16 code units).
            confirm_refund: Must be True when require_refund_confirm=True (the default).
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        blocked = self._check_writable("create_refund", client)
        if blocked is not None:
            return blocked
        if not self._enable_refunds:
            return {
                "ok": False,
                "code": "refunds_disabled",
                "detail": "Refund creation moves funds on-chain and is disabled by default; configure enable_refunds=True to opt in.",
            }
        if not isinstance(confirm_refund, bool):
            return {
                "ok": False,
                "code": "validation_error",
                "detail": "confirm_refund must be a boolean.",
            }
        if self._require_refund_confirm and not confirm_refund:
            return {
                "ok": False,
                "code": "confirmation_required",
                "detail": "Creating an on-chain refund moves merchant funds and requires confirm_refund=True.",
            }
        try:
            refund = client.create_refund(
                invoice_id=invoice_id,
                mode=mode,
                external_order_id=external_order_id,
            )
            return self._safe_return({"ok": True, "refund": refund.model_dump(exclude_none=True)})
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def get_refund(self, refund_id: str) -> dict[str, Any]:
        """Fetch a Paymos invoice refund by ID (GET /v1/refunds/{id}).

        Args:
            refund_id: Paymos refund identifier (uses withdrawal ID prefix, e.g. 'wdr_...').
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            refund = client.get_refund(refund_id)
            return self._safe_return({"ok": True, "refund": refund.model_dump(exclude_none=True)})
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def list_refunds(
        self,
        invoice_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: list[str] | None = None,
        created_from: str | None = None,
        created_to: str | None = None,
    ) -> dict[str, Any]:
        """List Paymos invoice refunds with cursor pagination and filters (GET /v1/refunds).

        Args:
            invoice_id: Optional Paymos invoice ID filter.
            limit: Optional page size between 1 and 100.
            cursor: Optional pagination cursor returned by a previous page.
            status: Optional list of refund statuses (created, pending_review, signed,
                cancelling, completed, failed, cancelled).
            created_from: Optional inclusive lower bound RFC 3339 timestamp with timezone (e.g. '2026-01-01T00:00:00Z').
            created_to: Optional exclusive upper bound RFC 3339 timestamp with timezone (e.g. '2026-02-01T00:00:00Z').
        """
        client = self._require_payment_client()
        if isinstance(client, dict):
            return client
        try:
            page = client.list_refunds(
                invoice_id=invoice_id,
                limit=limit,
                cursor=cursor,
                status=status,
                created_from=created_from,
                created_to=created_to,
            )
            return self._safe_return(
                {
                    "ok": True,
                    "items": [item.model_dump(exclude_none=True) for item in page.items],
                    "next_cursor": page.next_cursor,
                }
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    # -----------------------------------------------------------------------
    # Payout read tools (Opt-in Payout key rk_*)
    # -----------------------------------------------------------------------

    def get_balances(self) -> dict[str, Any]:
        """Retrieve unified available merchant balances per asset (GET /v1/balances).

        Requires an opt-in Paymos Payout API key (rk_*). Read-only; never initiates outbound transfers.
        """
        client = self._require_payout_client()
        if isinstance(client, dict):
            return client
        try:
            balances = client.get_balances()
            return self._safe_return(
                {
                    "ok": True,
                    "balances": [item.model_dump(exclude_none=True) for item in balances],
                }
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def get_withdrawal(self, withdrawal_id: str) -> dict[str, Any]:
        """Fetch a Paymos withdrawal by ID (GET /v1/withdrawals/{id}).

        Requires an opt-in Paymos Payout API key (rk_*).

        Args:
            withdrawal_id: Paymos withdrawal identifier (e.g. 'wdr_...').
        """
        client = self._require_payout_client()
        if isinstance(client, dict):
            return client
        try:
            withdrawal = client.get_withdrawal(withdrawal_id)
            return self._safe_return(
                {"ok": True, "withdrawal": withdrawal.model_dump(exclude_none=True)}
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    def list_withdrawals(
        self,
        limit: int | None = None,
        cursor: str | None = None,
        status: list[str] | None = None,
        external_order_id: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
    ) -> dict[str, Any]:
        """List Paymos withdrawals with cursor pagination and filters (GET /v1/withdrawals).

        Requires an opt-in Paymos Payout API key (rk_*).

        Args:
            limit: Optional page size between 1 and 100.
            cursor: Optional pagination cursor returned by a previous page.
            status: Optional list of withdrawal statuses (created, pending_review, signed,
                cancelling, completed, failed, cancelled).
            external_order_id: Optional merchant external order ID filter.
            created_from: Optional lower bound creation Unix timestamp in seconds.
            created_to: Optional upper bound creation Unix timestamp in seconds.
        """
        client = self._require_payout_client()
        if isinstance(client, dict):
            return client
        try:
            page = client.list_withdrawals(
                limit=limit,
                cursor=cursor,
                status=status,
                external_order_id=external_order_id,
                created_from=created_from,
                created_to=created_to,
            )
            return self._safe_return(
                {
                    "ok": True,
                    "items": [item.model_dump(exclude_none=True) for item in page.items],
                    "next_cursor": page.next_cursor,
                }
            )
        except Exception as exc:
            return _format_tool_error(exc, self._secret_values)

    # -----------------------------------------------------------------------
    # Offline webhook verification tool (Configured secret & trusted clock)
    # -----------------------------------------------------------------------

    def verify_webhook_signature(
        self,
        raw_body: str,
        signature_header: str,
    ) -> dict[str, Any]:
        """Verify a Paymos ``X-Webhook-Signature`` header offline using constant-time HMAC-SHA256.

        Always verifies against the ``webhook_secret``, ``webhook_tolerance_seconds``, and
        trusted clock configured on ``PaymosToolSpec`` (never overridable by LLM tool inputs).
        Supports dual-``v1`` key rotation headers (``t=<unix>,v1=<hex>[,v1=<hex>]``) without
        making any network call or requiring an API key.

        Args:
            raw_body: Exact raw UTF-8 webhook request body string as received over HTTP.
            signature_header: Value of the ``X-Webhook-Signature`` HTTP header.
        """
        if self._webhook_secret is None:
            return {
                "ok": False,
                "valid": False,
                "reason": "not_configured",
                "message": "Webhook signing secret is not configured on PaymosToolSpec.",
            }
        result = verify_webhook_signature_detailed(
            raw_body=raw_body,
            signature_header=signature_header,
            secret=self._webhook_secret,
            tolerance_seconds=self._webhook_tolerance_seconds,
            now_seconds=int(self._clock()),
        )
        payload: dict[str, Any] = {
            "ok": result.valid,
            "valid": result.valid,
            "signature_count": result.signature_count,
        }
        if result.timestamp is not None:
            payload["timestamp"] = result.timestamp
        if result.matched_index is not None:
            payload["matched_index"] = result.matched_index
        if result.skew_seconds is not None:
            payload["skew_seconds"] = result.skew_seconds
        if not result.valid:
            payload["reason"] = result.reason
            payload["message"] = result.message
        return self._safe_return(payload)
