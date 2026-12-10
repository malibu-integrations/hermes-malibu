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

Set your API key from [malibu.tech/console/keys](https://malibu.tech/console/keys):

```bash
export MALIBU_API_KEY="mp_..."
hermes --provider malibu
```

Or pick Malibu in `hermes model` and enter your key interactively.

## Featured Models

| Model ID | Context | Max Output | Notes |
|---|---:|---:|---|
| `zai-org/glm-5.3-flash-uncensored` | 200K | 65K | 1M free tokens/day |
| `deepseek/deepseek-v4.1-flash` | 1M | 131K | $0.02/$0.12 PAYG; $0.014/$0.105 on Malibu Plans |
| `deepseek/deepseek-v4.1-flash-uncensored` | 1M | 131K | $0.12/$0.48, BasedBench #4 of 51 (89%, 0 errors) |
| `deepseek/deepseek-v4.1-flash-uncensored-tee` | 1M | 131K | Hardware-attested Intel TDX / NVIDIA TEE |
| `google/gemini-4-neon` | 1M | 65K | $1.85/$9.25, zero 5h rolling caps |
| `anthropic/claude-sonnet-5.5` | 200K | 64K | Vision + tool calling |
| `openai/gpt-6.2-astra` | 400K | 128K | Vision + reasoning (`none` to `xhigh`) |
| `moonshotai/kimi-k3.1-pro-uncensored` | 1M | 131K | Uncensored reasoning + tools |

## Security & Disclosure

This plugin registers a single `malibu` model-provider profile at import and adds no tools, hooks, middleware, commands, or background daemons. Catalog queries hit `GET https://api.malibu.tech/v1/models` (or `MALIBU_BASE_URL` when set) with HTTP redirects disabled so `MALIBU_API_KEY` cannot leave the endpoint host.

## Links

- Documentation: https://malibu.tech/docs
- Model Catalog: https://malibu.tech/models
- Live Rate Card: https://api.malibu.tech/v1/rate-card
