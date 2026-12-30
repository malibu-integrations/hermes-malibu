# hermes-malibu

Official [Malibu](https://malibu.tech) model-provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent). Connects Hermes to `https://api.malibu.tech/v1` for uncensored, hardware-attested Intel TDX / NVIDIA TEE, and frontier models with live `/v1/models` catalog discovery.

## Highlights

- **GLM 5.3 Flash Uncensored** (`zai-org/glm-5.3-flash-uncensored`): 1M free tokens/day, no card required.
- **DeepSeek V4.1 Flash** (`deepseek/deepseek-v4.1-flash`): $0.02/$0.12 PAYG per 1M tokens, or $0.014/$0.105 on Builder+ Malibu Plans (`Starter Plan`, `Builder Plan`, `Pro Plan`, `Max Plan`).
- **DeepSeek V4.1 Flash Uncensored** (`deepseek/deepseek-v4.1-flash-uncensored`): $0.12/$0.48 per 1M tokens, BasedBench #4 of 51 at 89% with 0 errors.
- **Gemini 4 Neon** (`google/gemini-4-neon`): $1.85/$9.25 per 1M tokens, 1M context, 38% below retail, zero 5h rolling caps.

## Install

From the Hermes plugin catalog (once merged) or directly from GitHub:

```bash
hermes plugins install https://github.com/malibu-integrations/hermes-malibu
```

## Sign in

Sign in through your browser:

```bash
hermes auth add malibu
```

Hermes prints a short code and opens `https://malibu.tech/console/connect`. Check that the page shows the same code, then approve it. Hermes saves the API key Malibu issues for it; the key is listed under `hermes-agent` (or your `--label`) in [Console API keys](https://malibu.tech/console/keys), where you can revoke it. Over SSH or with `--no-browser`, open the printed link on any device.

To paste a key instead, create one at [malibu.tech/console/keys](https://malibu.tech/console/keys) and run `hermes auth add malibu --type api-key`, or set it in the environment:

```bash
export MALIBU_API_KEY="mp_..."
hermes --provider malibu
```

## Featured Models

| Model ID | Context | Max Output | Notes |
|---|---:|---:|---|
| `zai-org/glm-5.3-flash-uncensored` | 200K | 65K | 1M free tokens/day |
| `deepseek/deepseek-v4.1-flash` | 1M | 131K | $0.02/$0.12 PAYG; $0.014/$0.105 on Malibu Plans |
| `deepseek/deepseek-v4.1-flash-uncensored` | 1M | 131K | $0.12/$0.48, BasedBench #4 of 51 (89%, 0 errors) |
| `deepseek/deepseek-v4.1-flash-uncensored-tee` | 1M | 131K | Hardware-attested Intel TDX / NVIDIA TEE (requires local EHBP proxy) |
| `google/gemini-4-neon` | 1M | 65K | $1.85/$9.25, zero 5h rolling caps |
| `anthropic/claude-sonnet-5.5` | 200K | 64K | Vision + tool calling |
| `openai/gpt-6.2-astra` | 400K | 128K | Vision + reasoning (`none` to `xhigh`) |
| `moonshotai/kimi-k3.1-pro-uncensored` | 1M | 131K | Uncensored reasoning + tools |

### TEE / EHBP models

`-tee` models require client-sealed RFC 9458 EHBP, so plain HTTPS endpoints cannot call them directly. The plugin hides `-tee` models (and any catalog entry with `capabilities.ehbp` or `capabilities.ehbp_required` set to `true`) from auto-discovery on plain HTTPS. To use them in Hermes, start the local EHBP proxy with `npx @malibu-ai/sdk proxy` and point `MALIBU_BASE_URL` at it:

```bash
export MALIBU_BASE_URL="http://127.0.0.1:8473/v1"
hermes --provider malibu
```

When `MALIBU_BASE_URL` targets a loopback address (`localhost`, `127.0.0.1`, or `::1`), EHBP models stay visible in the catalog.

## On-demand delegation (`delegate/`)

If you want to keep Claude, GPT, or another model as your primary Hermes model
and delegate individual uncensored, low-cost, or free-tier turns to Malibu with
inline receipt metadata, install the separate standalone tool plugin in
[`delegate/`](delegate/README.md):

```bash
cp -r delegate ~/.hermes/plugins/malibu-delegate
hermes plugins enable malibu-delegate
```

## Security & Disclosure

The root catalog plugin registers a single `malibu` model-provider profile at import and adds no tools, hooks, middleware, commands, or background daemons. It uses the Python standard library only, sends no telemetry, and has no self-updater. The optional `delegate/` standalone plugin registers only the `malibu_delegate` tool when explicitly installed and enabled (see [`delegate/README.md`](delegate/README.md)).

- Catalog queries hit `GET https://api.malibu.tech/v1/models` (or `MALIBU_BASE_URL` when set) with HTTP redirects disabled, so `MALIBU_API_KEY` cannot leave the endpoint host.
- `hermes auth add malibu` calls `POST /v1/auth/device/start` and `POST /v1/auth/device/poll` on the same host (RFC 8628), over HTTPS only (or loopback HTTP), with redirects disabled. It sends only a client name (`hermes-agent` or your `--label`) and the device code. The issued key goes into Hermes's credential pool and is never printed or logged.

## Links

- Documentation: https://malibu.tech/docs
- Model Catalog: https://malibu.tech/models
- Live Rate Card: https://api.malibu.tech/v1/rate-card
