import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from tinyinfra.api.metrics import METRICS
from tinyinfra.api.schema import (
    GenerationRequest,
    GenerationResponse,
    OpenAIChatRequest,
    ServerInfoResponse,
)
from tinyinfra.api.security import authorize
from tinyinfra.engine.scheduler import BackpressureError, DrainingError

router = APIRouter()
logger = logging.getLogger("inference_engine")


def _admit(scheduler):
    try:
        scheduler.check_admission()
    except BackpressureError as e:
        raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": "1"}) from e
    except DrainingError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


def _prompt_tokens(tokenizer, messages: list[dict], kv_cache) -> list[int]:
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    tokens = tokenizer.encode(formatted)
    if len(tokens) >= kv_cache.max_seq_len:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt exceeds maximum context length of {kv_cache.max_seq_len}",
        )
    return tokens


def _finish_reason(generated: int, max_new: int) -> str:
    return "length" if generated >= max_new else "stop"


def _sse(data: dict | str) -> str:
    body = data if isinstance(data, str) else json.dumps(data)
    return f"data: {body}\n\n"


def _openai_chunk(cid: str, created: int, model: str, delta: dict, finish: str | None = None):
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


async def _stream_tokens(request, stream_gen, tokenizer, start=None):
    """Yield decoded text diffs; always close the engine stream on exit."""
    generated, printed = [], 0
    first = True
    try:
        async for token_id in stream_gen:
            if await request.is_disconnected():
                logger.info("Client disconnected, stopping generation.")
                break
            generated.append(token_id)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            if len(text) > printed:
                if first and start is not None:
                    METRICS.ttft.observe(time.perf_counter() - start)
                    first = False
                yield text[printed:], len(generated)
                printed = len(text)
    finally:
        await stream_gen.aclose()


@router.get("/info", response_model=ServerInfoResponse)
async def get_server_info(request: Request):
    kv_cache = request.app.state.kv_cache
    return ServerInfoResponse(
        model_name=request.app.state.model_name,
        max_seq_len=kv_cache.max_seq_len,
        max_batch_size=request.app.state.scheduler.max_batch_size,
    )


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request):
    scheduler = request.app.state.scheduler
    if not getattr(request.app.state, "ready", False) or scheduler.draining:
        raise HTTPException(status_code=503, detail="not ready")
    return {"status": "ready"}


@router.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request):
    return METRICS.render(request.app.state.scheduler)


@router.post("/generate", response_model=None, dependencies=[Depends(authorize)])
async def generate_endpoint(payload: GenerationRequest, request: Request):
    tokenizer = request.app.state.tokenizer
    scheduler = request.app.state.scheduler
    kv_cache = request.app.state.kv_cache

    messages = [msg.model_dump() for msg in payload.messages]
    tokens = _prompt_tokens(tokenizer, messages, kv_cache)
    _admit(scheduler)

    if not payload.stream:
        try:
            output_tokens = await scheduler.generate(
                prompt_tokens=tokens,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                p_value=payload.p_value,
                top_k=payload.top_k,
            )
        except Exception as e:
            logger.error("Error during generation: %s", e)
            raise HTTPException(status_code=500, detail="Generation failed") from e
        return GenerationResponse(
            text=tokenizer.decode(output_tokens, skip_special_tokens=True),
            tokens_generated=len(output_tokens),
            prompt_tokens=len(tokens),
            finish_reason=_finish_reason(len(output_tokens), payload.max_new_tokens),
        )

    start = time.perf_counter()

    async def event_stream():
        stream_gen = scheduler.generate_stream(
            prompt_tokens=tokens,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            p_value=payload.p_value,
            top_k=payload.top_k,
        )
        try:
            async for text, _ in _stream_tokens(request, stream_gen, tokenizer, start):
                yield _sse({"text": text, "done": False})
            yield _sse({"text": "", "done": True})
        except Exception as e:
            logger.error("Error during streaming generation: %s", e)
            yield _sse({"error": str(e), "done": True})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/v1/models", dependencies=[Depends(authorize)])
async def list_models(request: Request):
    return {
        "object": "list",
        "data": [{
            "id": request.app.state.model_name,
            "object": "model",
            "created": 0,
            "owned_by": "tinyinfra",
        }],
    }


@router.post("/v1/chat/completions", response_model=None, dependencies=[Depends(authorize)])
async def chat_completions(payload: OpenAIChatRequest, request: Request):
    tokenizer = request.app.state.tokenizer
    scheduler = request.app.state.scheduler
    kv_cache = request.app.state.kv_cache
    model_name = request.app.state.model_name

    messages = [msg.model_dump() for msg in payload.messages]
    tokens = _prompt_tokens(tokenizer, messages, kv_cache)
    _admit(scheduler)
    max_new = payload.max_tokens or 128
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if not payload.stream:
        try:
            out = await scheduler.generate(
                prompt_tokens=tokens,
                max_new_tokens=max_new,
                temperature=payload.temperature,
                p_value=payload.top_p,
                top_k=payload.top_k,
            )
        except Exception as e:
            logger.error("Error during generation: %s", e)
            raise HTTPException(status_code=500, detail="Generation failed") from e
        text = tokenizer.decode(out, skip_special_tokens=True)
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": _finish_reason(len(out), max_new),
            }],
            "usage": {
                "prompt_tokens": len(tokens),
                "completion_tokens": len(out),
                "total_tokens": len(tokens) + len(out),
            },
        }

    start = time.perf_counter()

    async def openai_stream():
        stream_gen = scheduler.generate_stream(
            prompt_tokens=tokens,
            max_new_tokens=max_new,
            temperature=payload.temperature,
            p_value=payload.top_p,
            top_k=payload.top_k,
        )
        n = 0
        try:
            yield _sse(_openai_chunk(cid, created, model_name, {"role": "assistant"}))
            async for text, n in _stream_tokens(request, stream_gen, tokenizer, start):
                yield _sse(_openai_chunk(cid, created, model_name, {"content": text}))
            yield _sse(_openai_chunk(cid, created, model_name, {}, _finish_reason(n, max_new)))
            yield _sse("[DONE]")
        except Exception as e:
            logger.error("Error during streaming generation: %s", e)
            yield _sse({"error": str(e)})
            yield _sse("[DONE]")

    return StreamingResponse(openai_stream(), media_type="text/event-stream")
