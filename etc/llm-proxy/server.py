#!/usr/bin/env python3
"""
OpenAI-compatible API proxy that routes LLM calls through the
Superconductor platform gateway (ANTHROPIC_BASE_URL).

All billing goes through your Superconductor account credits.

Endpoints:
    POST /v1/chat/completions   — OpenAI-format chat (streaming & non-streaming)
    GET  /v1/models             — List available models

Usage:
    python server.py --port 9876
"""

import argparse
import json
import os
import secrets
import sys
import time
import uuid
from typing import AsyncGenerator

import anthropic
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI(title="Superconductor LLM Proxy (OpenAI-Compatible)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PROXY_API_KEY: str = ""
CLIENT: anthropic.AsyncAnthropic | None = None

MODEL_ALIASES = {
    "gpt-4o": "claude-sonnet-4-6",
    "gpt-4o-mini": "claude-haiku-4-5-20251001",
    "gpt-4-turbo": "claude-opus-4-6",
    "gpt-4": "claude-opus-4-6",
    "gpt-3.5-turbo": "claude-haiku-4-5-20251001",
}

AVAILABLE_MODELS = [
    {"id": "claude-sonnet-5", "name": "Claude Sonnet 5"},
    {"id": "claude-fable-5", "name": "Claude Fable 5"},
    {"id": "claude-opus-4-8", "name": "Claude Opus 4.8"},
    {"id": "claude-opus-4-7", "name": "Claude Opus 4.7"},
    {"id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6"},
    {"id": "claude-opus-4-6", "name": "Claude Opus 4.6"},
    {"id": "claude-haiku-4-5-20251001", "name": "Claude Haiku 4.5"},
]


def resolve_model(model: str) -> str:
    return MODEL_ALIASES.get(model, model)


def verify_api_key(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else auth
    if not token or token != PROXY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def extract_system_and_messages(
    messages: list[dict],
) -> tuple[str | None, list[dict]]:
    system_parts = []
    api_messages = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        system_parts.append(part["text"])
                    elif isinstance(part, str):
                        system_parts.append(part)
            else:
                system_parts.append(str(content))
        elif role in ("user", "assistant"):
            api_messages.append({"role": role, "content": content})

    if api_messages and api_messages[0]["role"] == "assistant":
        api_messages.insert(0, {"role": "user", "content": ""})

    merged: list[dict] = []
    for msg in api_messages:
        if merged and merged[-1]["role"] == msg["role"]:
            prev = merged[-1]["content"]
            curr = msg["content"]
            merged[-1]["content"] = f"{prev}\n{curr}" if isinstance(prev, str) and isinstance(curr, str) else curr
        else:
            merged.append(msg)

    system = "\n\n".join(system_parts) if system_parts else None
    return system, merged


def build_params(body: dict) -> dict:
    model = resolve_model(body.get("model", "claude-sonnet-4-6"))
    system, messages = extract_system_and_messages(body.get("messages", []))

    params: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens") or 4096,
    }

    if system:
        params["system"] = system
    if body.get("temperature") is not None:
        params["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        params["top_p"] = body["top_p"]
    if body.get("stop"):
        stop = body["stop"]
        params["stop_sequences"] = stop if isinstance(stop, list) else [stop]

    return params


def make_chunk(
    chunk_id: str,
    model: str,
    delta_content: str | None = None,
    delta_role: str | None = None,
    finish_reason: str | None = None,
) -> str:
    delta: dict = {}
    if delta_role:
        delta["role"] = delta_role
    if delta_content is not None:
        delta["content"] = delta_content

    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


async def stream_response(body: dict) -> AsyncGenerator[str, None]:
    params = build_params(body)
    model = params["model"]
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    yield make_chunk(chunk_id, model, delta_role="assistant")

    try:
        async with CLIENT.messages.stream(**params) as stream:
            async for event in stream:
                if event.type == "content_block_delta":
                    if hasattr(event.delta, "text"):
                        yield make_chunk(chunk_id, model, delta_content=event.delta.text)
                elif event.type == "message_delta":
                    stop = getattr(event.delta, "stop_reason", None)
                    finish = "stop" if stop == "end_turn" else (stop or "stop")
                    yield make_chunk(chunk_id, model, finish_reason=finish)
    except anthropic.APIError as e:
        error_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [],
            "error": {"message": str(e), "type": "api_error"},
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"

    yield "data: [DONE]\n\n"


@app.get("/v1/models")
async def list_models(request: Request):
    verify_api_key(request)
    models = []
    for m in AVAILABLE_MODELS:
        models.append(
            {
                "id": m["id"],
                "object": "model",
                "created": 1700000000,
                "owned_by": "anthropic",
                "permission": [],
                "root": m["id"],
                "parent": None,
            }
        )
    for alias, target in MODEL_ALIASES.items():
        models.append(
            {
                "id": alias,
                "object": "model",
                "created": 1700000000,
                "owned_by": "anthropic-alias",
                "permission": [],
                "root": target,
                "parent": None,
            }
        )
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    verify_api_key(request)
    body = await request.json()
    stream = body.get("stream", False)

    if stream:
        return StreamingResponse(
            stream_response(body),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    params = build_params(body)
    try:
        response = await CLIENT.messages.create(**params)
    except anthropic.AuthenticationError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except anthropic.RateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except anthropic.APIError as e:
        raise HTTPException(status_code=getattr(e, "status_code", 500) or 500, detail=str(e))

    content = ""
    for block in response.content:
        if block.type == "text":
            content += block.text

    stop_reason = response.stop_reason
    finish_reason = "stop" if stop_reason == "end_turn" else (stop_reason or "stop")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": params["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


def main():
    global PROXY_API_KEY, CLIENT

    parser = argparse.ArgumentParser(description="Superconductor LLM Proxy")
    parser.add_argument("--port", type=int, default=9876, help="Port (default: 9876)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--proxy-api-key", type=str, default=None, help="API key for this proxy")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "") or os.environ.get("ANTHROPIC_URL", "")

    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY env var not set", file=sys.stderr)
        sys.exit(1)
    if not base_url:
        print("ERROR: ANTHROPIC_BASE_URL env var not set", file=sys.stderr)
        sys.exit(1)

    CLIENT = anthropic.AsyncAnthropic(api_key=api_key, base_url=base_url)

    PROXY_API_KEY = args.proxy_api_key or os.environ.get("PROXY_API_KEY", "")
    if not PROXY_API_KEY:
        PROXY_API_KEY = f"sk-proxy-{secrets.token_hex(24)}"

    print("=" * 60)
    print("  Superconductor LLM Proxy (OpenAI-Compatible)")
    print("=" * 60)
    print(f"  Gateway  : {base_url}")
    print(f"  Base URL : http://{args.host}:{args.port}/v1")
    print(f"  API Key  : {PROXY_API_KEY}")
    print()
    print("  Endpoints:")
    print(f"    POST http://{args.host}:{args.port}/v1/chat/completions")
    print(f"    GET  http://{args.host}:{args.port}/v1/models")
    print()
    print("  Billing  : Superconductor platform credits")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
