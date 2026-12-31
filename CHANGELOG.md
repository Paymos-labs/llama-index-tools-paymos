# Changelog

All notable changes to `llama-index-tools-paymos` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.1] - 2026-12-31

- fix(plugins): fix llama-index-tools-paymos mypy dict typing and nx-paymos SemVer User-Agent assertion

## [1.0.0] - 2026-12-10

### Added

- Initial production release of `llama-index-tools-paymos` structured as a PEP 420 namespace package (`llama_index.tools.paymos`) compatible with PyPI and LlamaHub (`run-llama/llama_index`).
- `PaymosToolSpec(BaseToolSpec)` exposing key-scoped Paymos Merchant API v1 tools for invoices (`create_invoice`, `get_invoice`, `list_invoices`, `cancel_invoice`), permanent payment channels (`create_payment_channel`, `get_payment_channel`, `list_payment_channels`), refund inspection (`get_refund`, `list_refunds`), strictly opt-in money-moving `create_refund` (`enable_refunds=True`, `confirm_refund=True`), opt-in payout reads (`get_balances`, `get_withdrawal`, `list_withdrawals`), and offline `verify_webhook_signature` verified against host-configured `webhook_secret`, `webhook_tolerance_seconds`, and trusted clock.
- Optional `read_only` mode on `PaymosToolSpec` and `PaymosClient`, plus explicit `confirm_cancel` and `confirm_refund` confirmation guards.
- `PaymosClient` with canonical HMAC-SHA256 request signing (`Authorization: HMAC-SHA256 ...` + `X-Request-Timestamp`), strict `pk_*` / `rk_*` key-scope isolation, single HTTPS-only anti-SSRF origin enforcement (`https://api.paymos.io`), `trust_env=False`, `follow_redirects=False`, bounded 5 MiB response reading, strict RFC 9457 `ProblemDetails` parsing (`PaymosApiError`) with JSON Unicode-escape-safe secret redaction, and context manager lifecycle management.
- Offline dual-`v1` webhook verification (`verify_webhook_signature`, `verify_webhook_signature_detailed`, `construct_webhook_event`, `WebhookVerifier`) supporting key rotation, replay tolerance checks, and bounded header/signature/body limits.
