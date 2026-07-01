# Superconductor LLM Proxy (OpenAI-Compatible)

An OpenAI-compatible API server that routes LLM calls through the Superconductor platform gateway. All billing goes through your Superconductor account credits.

## Quick Start

```bash
cd etc/llm-proxy
pip install -r requirements.txt
python server.py --port 9876
```

The server reads `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL` from the environment (pre-configured in Superconductor instances).

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | Chat completions (streaming & non-streaming) |
| `GET`  | `/v1/models` | List available models |
| `GET`  | `/health` | Health check |

## Usage Examples

### Non-streaming

```bash
curl http://localhost:9876/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Streaming (SSE)

```bash
curl -N http://localhost:9876/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9876/v1",
    api_key="YOUR_API_KEY",
)

# Non-streaming
response = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Explain quantum computing"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Available Models

| Model ID | Description |
|----------|-------------|
| `claude-sonnet-5` | Claude Sonnet 5 |
| `claude-fable-5` | Claude Fable 5 |
| `claude-opus-4-8` | Claude Opus 4.8 |
| `claude-opus-4-7` | Claude Opus 4.7 |
| `claude-sonnet-4-6` | Claude Sonnet 4.6 |
| `claude-opus-4-6` | Claude Opus 4.6 |
| `claude-haiku-4-5-20251001` | Claude Haiku 4.5 |

### OpenAI Aliases

| OpenAI Model | Maps To |
|-------------|---------|
| `gpt-4o` | `claude-sonnet-4-6` |
| `gpt-4o-mini` | `claude-haiku-4-5-20251001` |
| `gpt-4-turbo` | `claude-opus-4-6` |
| `gpt-4` | `claude-opus-4-6` |
| `gpt-3.5-turbo` | `claude-haiku-4-5-20251001` |

## Configuration

| Env Variable | CLI Flag | Default | Description |
|-------------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | (from Superconductor env) | Gateway API key |
| `ANTHROPIC_BASE_URL` | — | (from Superconductor env) | Gateway URL |
| `PROXY_API_KEY` | `--proxy-api-key` | auto-generated | Key clients use to authenticate |
| — | `--port` | `9876` | Server port |
| — | `--host` | `0.0.0.0` | Bind address |

## Supported Parameters

- `model` — Model ID or OpenAI alias
- `messages` — Array of `{role, content}` objects (`system`, `user`, `assistant`)
- `stream` — `true` for SSE streaming
- `temperature` — Sampling temperature
- `top_p` — Nucleus sampling
- `max_tokens` / `max_completion_tokens` — Maximum output tokens
- `stop` — Stop sequences (string or array)
