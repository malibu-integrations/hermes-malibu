# malibu-delegate (Hermes Agent Standalone Tool Plugin)

Keep Claude, GPT, or any other model as your primary Hermes model and delegate
individual uncensored, low-cost, or free-tier turns to Malibu on demand with the
`malibu_delegate` tool.

This standalone plugin lives in `delegate/` so the root `model-provider` plugin
stays strictly limited to `providers.register_provider()` with no extra tools or
hooks.

## Install

```bash
git clone https://github.com/malibu-integrations/hermes-malibu.git
cp -r hermes-malibu/delegate ~/.hermes/plugins/malibu-delegate
export MALIBU_API_KEY="mp_your_api_key_here"
hermes plugins enable malibu-delegate
```

Optional environment variables:

- `MALIBU_BASE_URL`: defaults to `https://api.malibu.tech/v1`. You can point it
  at `https://exchange.malibu.tech/v1` or a loopback EHBP proxy such as
  `http://127.0.0.1:8473/v1`.
- `MALIBU_DELEGATE_MODEL`: overrides the default preset model when `model` and
  `preset` are not passed to the tool.

## Tool parameters (`malibu_delegate`)

| Parameter | Type | Description |
| --- | --- | --- |
| `prompt` | string (required) | Prompt text to send to Malibu. |
| `system` | string | Optional system message for the delegated turn. |
| `model` | string | Explicit model ID. Overrides `preset` and `MALIBU_DELEGATE_MODEL`. |
| `preset` | `uncensored` \| `low_cost` \| `free` | Default `uncensored` (`deepseek/deepseek-v4.1-flash-uncensored`). `low_cost` uses `deepseek/deepseek-v4.1-flash`. `free` uses `zai-org/glm-5.3-flash-uncensored`. |
| `base_url` | string | Optional endpoint override restricted to `api.malibu.tech`, `exchange.malibu.tech`, loopback, or the host in `MALIBU_BASE_URL`. |
| `sort` | `latency` \| `throughput` \| `price` \| `privacy` | Sends `X-Malibu-Sort`. |
| `max_tokens` | integer | Default `2048`, clamped to `1..32768`. |
| `temperature` | number | Optional, clamped to `0.0..2.0`. |
| `free_only` | boolean | Sends `X-CE-Free-Only: true` for Exchange `$0` offers. |
| `include_receipt` | boolean | Default `true`. Includes inline receipt headers, decoded tuple, and metadata URL. |

## Inline receipt fields

Requests always run with `stream: false` so Malibu can return
`X-MacProvider-Receipt` when issued:

- `receipt.request_id` (`X-Request-ID`)
- `receipt.provider_id` (`X-Provider-Id`)
- `receipt.signed_receipt_header` (raw `X-MacProvider-Receipt`, when present)
- `receipt.receipt_decoded` (parsed JSON tuple from the first segment of `<b64-tuple>.<b64-sig>`)
- `receipt.exchange_receipt` (passed through when an Exchange response includes a receipt object)
- `receipt.receipt_metadata_url` (`https://api.malibu.tech/v1/receipts/<request_id>` when on `api.malibu.tech`)

`X-MacProvider-Receipt` is issued on roughly a quarter to a third of
non-streaming `POST /v1/chat/completions` responses, and offline verification of
current receipts is pending a verifier update. Keep the receipt alongside the
raw request and response bodies, or check `receipt_metadata_url` for settlement
metadata (metadata is not signed proof). See
[https://malibu.tech/docs/guides/receipts](https://malibu.tech/docs/guides/receipts).

## Security boundary

- Python standard library only; zero external dependencies.
- `base_url` overrides are allowlisted to `api.malibu.tech`,
  `exchange.malibu.tech`, loopback, or the host configured in `MALIBU_BASE_URL`
  so prompt injection cannot redirect `MALIBU_API_KEY` to an arbitrary server.
- HTTP redirects are refused, `Authorization` headers are sent only over HTTPS
  or loopback HTTP, responses are capped at 4 MiB, and API keys are redacted
  from error messages.
- `-tee` models require client-sealed RFC 9458 EHBP and are refused on plain
  HTTPS endpoints; start `npx @malibu-ai/sdk proxy` and point `MALIBU_BASE_URL`
  at `http://127.0.0.1:8473/v1` to call them.
