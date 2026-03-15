"""OpenAI-compatible API server for GPU Splitter.

Exposes the loaded model via a REST API that's compatible with the
OpenAI Chat Completions API format. This lets you use GPU Splitter
as a drop-in local backend for any app that supports OpenAI's API.

Requires: pip install fastapi uvicorn
"""

import json
import time
import uuid
from collections.abc import AsyncIterator

from src.backends.base import InferenceBackend

# Lazy imports for optional dependencies
_fastapi = None
_uvicorn = None


def _ensure_deps():
    global _fastapi, _uvicorn
    if _fastapi is None:
        try:
            import fastapi
            import uvicorn
            _fastapi = fastapi
            _uvicorn = uvicorn
        except ImportError:
            raise ImportError(
                "API server requires FastAPI and Uvicorn. Install them:\n"
                "  pip install fastapi uvicorn"
            )


def create_app(backend: InferenceBackend, model_name: str = "gpu-splitter"):
    """Create a FastAPI app with OpenAI-compatible endpoints."""
    _ensure_deps()
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse, JSONResponse
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="GPU Splitter API", version="1.0.0")

    # Allow CORS for local dev tools
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "gpu-splitter",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()

        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 2048)
        temperature = body.get("temperature", 0.7)
        top_p = body.get("top_p", 0.9)
        stream = body.get("stream", False)

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        # Estimate prompt tokens (~4 chars per token for English text)
        prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4

        if stream:
            return StreamingResponse(
                _stream_chat(
                    backend, messages, max_tokens, temperature,
                    top_p, request_id, created, model_name,
                ),
                media_type="text/event-stream",
            )
        else:
            # Non-streaming response
            full_text = []
            for token in backend.chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
            ):
                full_text.append(token)

            content = "".join(full_text)
            completion_tokens = len(full_text)

            return JSONResponse({
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            })

    @app.get("/health")
    async def health():
        return {"status": "ok", "model_loaded": backend.is_loaded}

    return app


async def _stream_chat(
    backend, messages, max_tokens, temperature, top_p,
    request_id, created, model_name,
):
    """Yield SSE-formatted streaming chunks."""
    # Estimate prompt tokens (~4 chars per token for English text)
    prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4
    completion_tokens = 0

    for token in backend.chat(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=True,
    ):
        completion_tokens += 1
        chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": token},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Send final chunk with usage stats
    final_chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def run_server(
    backend: InferenceBackend,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str = "gpu-splitter",
):
    """Start the API server."""
    _ensure_deps()
    app = create_app(backend, model_name)

    from rich.console import Console
    from rich.panel import Panel
    console = Console()
    console.print(Panel(
        f"[bold]GPU Splitter API Server[/bold]\n"
        f"[dim]OpenAI-compatible endpoint[/dim]\n\n"
        f"Base URL: [green]http://{host}:{port}/v1[/green]\n"
        f"Model: [cyan]{model_name}[/cyan]\n\n"
        f"[dim]Use with any OpenAI-compatible client:[/dim]\n"
        f'  OPENAI_BASE_URL=http://localhost:{port}/v1\n'
        f'  OPENAI_API_KEY=not-needed',
        style="cyan",
    ))

    _uvicorn.run(app, host=host, port=port, log_level="info")
