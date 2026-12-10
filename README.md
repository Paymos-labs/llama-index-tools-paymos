# llama-index-tools-paymos

[![Version](https://img.shields.io/badge/version-1.0.0-FF6B35)](https://github.com/Paymos-labs/llama-index-tools-paymos)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/Paymos-labs/llama-index-tools-paymos)
[![LlamaIndex](https://img.shields.io/badge/llama--index--core-%3E%3D0.13.0%2C%3C0.15-blueviolet)](https://developers.llamaindex.ai)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/Paymos-labs/llama-index-tools-paymos/blob/main/LICENSE)

Official **LlamaIndex** `BaseToolSpec` integration (`llama_index.tools.paymos`) for [Paymos](https://paymos.io) — a custodial crypto payment processor for stablecoins and tokenized gold.

Equip your LlamaIndex agents and workflows with typed, least-privilege tools for hosted crypto invoicing, permanent payment channels, server-calculated invoice refunds (strictly opt-in), opt-in merchant balance and withdrawal inspection, and 100% offline dual-`v1` webhook signature verification — backed by canonical HMAC-SHA256 request signing, strict anti-SSRF HTTPS enforcement (`trust_env=False`, `follow_redirects=False`), RFC 9457 `ProblemDetails` parsing, and JSON-aware secret redaction across every return and error path.

## Supported Assets, Networks & Pricing

- **4 stablecoins + 1 gold-backed asset:** Accept **USDT**, **USDC**, **USD1**, **DAI** (4 stablecoins) and **XAUT** (1 gold-backed asset — not a stablecoin) across **13 mainnet deposit networks** (`TRON`/`TRC20`, `ETH`/`ERC20`, `BSC`/`BEP20`, `POLYGON`, `ARBITRUM`, `OPTIMISM`, `BASE`, `AVALANCHE`/`AVAX`, `SOLANA`/`SOL`, `TON`, `NEAR`, `SUI`, `PLASMA`) and **11 withdrawal networks** (`NEAR` and `SUI` are deposit-only). Price invoices in any of those 5 crypto assets or **45 fiat currencies**. See [Supported Currencies](https://paymos.io/docs/supported-currencies).
- **Unified double-entry custodial ledger:** Merchant balances are held per asset in the Paymos double-entry ledger with no reserves, no rolling reserves, and no settlement holding periods. Custodied funds are never lent out, staked, or used to generate yield.
- **Transparent pricing:** **1.0%** standard incoming processing fee per settled transfer (configurable `0–100%` pass-through via `customer_fee_percent`; **0.3%** Enterprise rate available on request), **0% Paymos withdrawal commission** (disclosed, subsidised network fee only), and **100% of `amount + fee` returned** on failed or cancelled payouts. See [Paymos Pricing](https://paymos.io/pricing).
- **Single API origin & key-scope isolation:** Both Sandbox (`pk_test_*` / `rk_test_*`) and Production (`pk_live_*` / `rk_live_*`) use `https://api.paymos.io`. Requests are signed with canonical HMAC-SHA256 (`Authorization: HMAC-SHA256 <api_key_id>:<base64_signature>` + `X-Request-Timestamp`). Payment tools (`pk_*`) and opt-in Payout tools (`rk_*`) are strictly isolated by key scope.
- **Compliance & self-serve onboarding:** Automated AML/KYT screening runs on incoming deposits and outgoing withdrawals in Production (Sandbox is not screened). Onboarding is self-serve with no KYC or KYB documents gating sign-up or Production access.

## Installation

```bash
pip install llama-index-tools-paymos
```

Requires **Python 3.11+**, **`llama-index-core>=0.13.0,<0.15`**, **`httpx>=0.27.0,<1.0`**, and **`pydantic>=2.0.0,<3.0`**.

## Quickstart

### 1. Load Paymos Tools into a LlamaIndex Agent

Export your Paymos Payment API credentials (`pk_test_*` for Sandbox or `pk_live_*` for Production):

```bash
export PAYMOS_API_KEY="pk_test_..."
export PAYMOS_API_SECRET="<your-paymos-api-secret>"
export PAYMOS_PROJECT_ID="prj_..."
```

Create a `PaymosToolSpec` and convert it to LlamaIndex `FunctionTool` objects with `.to_tool_list()`:

```python
from llama_index.tools.paymos import PaymosToolSpec

with PaymosToolSpec.from_env() as paymos_spec:
    tools = paymos_spec.to_tool_list()
    # Pass `tools` directly into a LlamaIndex FunctionAgent / ReActAgent / Workflow
    print([tool.metadata.name for tool in tools])
```

Using `with PaymosToolSpec(...) as paymos_spec:` cleanly closes internally created `httpx.Client` connection pools on exit while leaving any caller-owned `PaymosClient` instances untouched.

### 2. Opt-In Refunds (`enable_refunds=True`), Opt-In Payout Reads (`rk_*`), & Safety Controls

- **Refund creation (`create_refund`) moves merchant funds on-chain and is disabled by default.** To opt in, set `enable_refunds=True` (or `PAYMOS_ENABLE_REFUNDS=true` with `from_env()`). By default (`require_refund_confirm=True`), callers must also explicitly pass `confirm_refund=True`.
- **Payout read tools (`get_balances`, `get_withdrawal`, `list_withdrawals`)** are strictly opt-in and are only exposed when a dedicated Payout API key (`rk_test_*` or `rk_live_*`) and secret are configured.
- Set `read_only=True` to expose only read-only inspection tools (and configured offline webhook verification).

```python
from llama_index.tools.paymos import PaymosToolSpec

with PaymosToolSpec(
    api_key="pk_test_...",
    api_secret="<payment-secret>",
    project_id="prj_...",
    payout_api_key="rk_test_...",
    payout_api_secret="<payout-secret>",
    webhook_secret="<webhook-secret>",
    webhook_tolerance_seconds=300,
    enable_refunds=True,          # Opt-in to money-moving create_refund
    require_refund_confirm=True,  # Require confirm_refund=True on create_refund (default)
    require_cancel_confirm=True,  # Require confirm_cancel=True on cancel_invoice
) as spec:
    tools = spec.to_tool_list()
```

> **Security note:** Keep `rk_*` Payout keys strictly isolated from `pk_*` Payment keys, and configure an IP allowlist on live Payout keys in Production when withdrawal address whitelisting is disabled.

### 3. 100% Offline Webhook Verification (No API Key Required)

Configure `webhook_secret` (and optional `webhook_tolerance_seconds`) directly on `PaymosToolSpec` or via `PAYMOS_WEBHOOK_SECRET` / `PAYMOS_WEBHOOK_TOLERANCE_SECONDS`. The LLM-facing `verify_webhook_signature(raw_body, signature_header)` tool always verifies against the host-configured secret, tolerance window, and trusted clock — LLMs cannot override the secret, tolerance, or timestamp:

```python
from llama_index.tools.paymos import (
    PaymosToolSpec,
    WebhookVerifier,
    verify_webhook_signature,
)

# Standalone offline verification (supports dual-v1 secret rotation)
is_valid = verify_webhook_signature(
    raw_body=raw_request_bytes,
    signature_header=request.headers["X-Webhook-Signature"],
    secret=webhook_secret,
    tolerance_seconds=300,
)

# Or parse and validate the full event envelope
verifier = WebhookVerifier(secret=webhook_secret, tolerance_seconds=300)
event = verifier.construct_event(
    raw_body=raw_request_bytes,
    signature_header=request.headers["X-Webhook-Signature"],
)

# Or expose only the offline webhook verification tool to an agent (no API key needed)
offline_tools = PaymosToolSpec(
    webhook_secret=webhook_secret,
    webhook_tolerance_seconds=300,
).to_tool_list()
```

### 4. Direct `PaymosClient` Usage

```python
from llama_index.tools.paymos import PaymosClient

with PaymosClient(
    api_key="pk_test_...",
    api_secret="<payment-secret>",
    project_id="prj_...",
) as client:
    invoice = client.create_invoice(
        amount="49.00",
        currency="USD",
        external_order_id="order-2026-001",
    )
    print(invoice.invoice_id, invoice.payment_url)
```

## Available Tools

| Tool Name | Endpoint | Key Scope | Registration | Description |
| --- | --- | --- | --- | --- |
| `create_invoice` | `POST /v1/invoices` | Payment (`pk_*`) | Default (writable) | Create a hosted checkout invoice in 5 crypto assets or 45 fiat currencies |
| `get_invoice` | `GET /v1/invoices/{id}` | Payment (`pk_*`) | Default | Retrieve invoice status, payment details, and `payment_url` |
| `list_invoices` | `GET /v1/invoices` | Payment (`pk_*`) | Default | Cursor-paginated invoice listing with status, project, and Unix timestamp filters |
| `cancel_invoice` | `POST /v1/invoices/{id}/cancel` | Payment (`pk_*`) | Default (writable) | Cancel an `awaiting_client` invoice with a mandatory reason (1–500 UTF-16 code units; returns `409 invoice_cannot_be_cancelled` in other statuses) |
| `create_payment_channel` | `POST /v1/payment-channels` | Payment (`pk_*`) | Default (writable) | Create or idempotently retrieve a permanent customer deposit channel |
| `get_payment_channel` | `GET /v1/payment-channels/{id}` | Payment (`pk_*`) | Default | Retrieve channel status, per-network addresses, and live token minimums |
| `list_payment_channels` | `GET /v1/payment-channels` | Payment (`pk_*`) | Default | Cursor-paginated listing of permanent payment channels |
| `create_refund` | `POST /v1/refunds` | Payment (`pk_*`) | Opt-in (`enable_refunds=True`) | Create a server-calculated `full` or `overpayment` refund to the first deposit sender (`confirm_refund=True` required by default) |
| `get_refund` | `GET /v1/refunds/{id}` | Payment (`pk_*`) | Default | Retrieve a refund by its `wdr_*` identifier |
| `list_refunds` | `GET /v1/refunds` | Payment (`pk_*`) | Default | Cursor-paginated refund listing with `invoice_id`, `status`, and RFC 3339 date filters |
| `get_balances` | `GET /v1/balances` | Payout (`rk_*`) | Opt-in (`rk_*`) | Read unified available merchant balances per asset |
| `get_withdrawal` | `GET /v1/withdrawals/{id}` | Payout (`rk_*`) | Opt-in (`rk_*`) | Retrieve withdrawal status, fee, and transaction hash |
| `list_withdrawals` | `GET /v1/withdrawals` | Payout (`rk_*`) | Opt-in (`rk_*`) | Cursor-paginated withdrawal listing with status and Unix timestamp filters |
| `verify_webhook_signature` | Offline | `webhook_secret` | Opt-in (`webhook_secret`) | Constant-time HMAC-SHA256 verification of `X-Webhook-Signature` (`t=...,v1=...`) using host-configured secret and clock |

> **Note on Refunds & Idempotency:** On the Paymos Merchant API v1, refund amounts and destination addresses (the sender of the first saved deposit on the invoice) are calculated exclusively on the server during `POST /v1/refunds` (`mode="full"` or `mode="overpayment"`). Idempotency uses payload keys (`external_order_id` on invoices/refunds/withdrawals and `(project_id, external_id)` on payment channels). Every tool returns a redacted, JSON-serializable dictionary (`{"ok": True, ...}` on success or `{"ok": False, "code": ..., "detail": ...}` on failure).

## Documentation & Links

- [Paymos Homepage](https://paymos.io)
- [Paymos API Overview](https://paymos.io/docs/overview)
- [Paymos Server SDKs](https://paymos.io/docs/server-sdks)
- [Paymos Webhooks Guide](https://paymos.io/docs/webhooks)
- [Paymos Supported Currencies](https://paymos.io/docs/supported-currencies)
- [Paymos Pricing](https://paymos.io/pricing)

## License

MIT — see [LICENSE](https://github.com/Paymos-labs/llama-index-tools-paymos/blob/main/LICENSE).
