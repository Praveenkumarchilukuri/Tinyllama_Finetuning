"""
FastAPI server for local LLM inference using a GGUF-quantized model.

Provides two endpoints:
  POST /generate          - Standard JSON response
  POST /generate/stream   - Server-Sent Events (SSE) streaming response
  GET  /health            - Health check

Run with:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import time
import asyncio
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager

from llama_cpp import Llama

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.schemas import GenerateRequest, GenerateResponse, HealthResponse

# ─── Configuration ──────────────────────────────────────────────────────────

# Path to the GGUF model file
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs", "gguf", "tinyllama-finetuned-Q4_K_M.gguf"
    ),
)

# Model parameters
N_CTX = int(os.environ.get("N_CTX", "512"))          # Context window size
N_THREADS = int(os.environ.get("N_THREADS", "0"))    # 0 = auto-detect
N_GPU_LAYERS = int(os.environ.get("N_GPU_LAYERS", "-1"))  # -1 = all layers on GPU

# Global model instance
llm: Optional[Llama] = None


# ─── Application Lifecycle ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global llm

    print(f"Loading GGUF model from: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Set the MODEL_PATH environment variable to point to your GGUF model.")
        print("Example: set MODEL_PATH=path/to/your/model.gguf")
    else:
        start = time.time()
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS if N_THREADS > 0 else None,
            n_gpu_layers=N_GPU_LAYERS,
            verbose=False,
        )
        elapsed = time.time() - start
        print(f"Model loaded in {elapsed:.1f}s")

    yield  # Application runs here

    # Cleanup
    llm = None
    print("Model unloaded")


# ─── FastAPI App ────────────────────────────────────────────────────────────

app = FastAPI(
    title="TinyLlama Fine-Tuned API",
    description="Local LLM inference API using a LoRA fine-tuned & GGUF-quantized TinyLlama model",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helper: Format prompt ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful, knowledgeable, and concise AI assistant. "
    "Answer questions accurately and provide clear explanations."
)

def format_prompt(user_prompt: str) -> str:
    """Format user input into TinyLlama ChatML template."""
    return (
        f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
        f"<|user|>\n{user_prompt}</s>\n"
        f"<|assistant|>\n"
    )


# ─── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check if the API and model are operational."""
    return HealthResponse(
        status="healthy" if llm is not None else "model_not_loaded",
        model_loaded=llm is not None,
        model_path=MODEL_PATH,
    )


@app.post("/generate", response_model=GenerateResponse, tags=["Generation"])
async def generate(request: GenerateRequest):
    """Generate a response from the model (standard JSON response).

    This endpoint returns the complete response at once after generation
    finishes. For real-time token streaming, use /generate/stream instead.
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Format the prompt
    formatted_prompt = format_prompt(request.prompt)

    # Generate response
    start_time = time.time()

    output = llm(
        formatted_prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop=["</s>", "\n\n\n"],  # Stop at end-of-sequence token
        echo=False,
    )

    latency_ms = (time.time() - start_time) * 1000

    # Extract generated text
    generated_text = output["choices"][0]["text"].strip()
    tokens_used = output["usage"]["completion_tokens"]

    return GenerateResponse(
        response=generated_text,
        tokens_used=tokens_used,
        latency_ms=round(latency_ms, 1),
        model=os.path.basename(MODEL_PATH),
    )


@app.post("/generate/stream", tags=["Generation"])
async def generate_stream(request: GenerateRequest):
    """Generate a response with Server-Sent Events (SSE) streaming.

    Tokens are sent as they are generated, providing real-time output.
    Each SSE event contains a JSON object with the token text.

    Use with EventSource API in JavaScript or similar SSE clients.
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    formatted_prompt = format_prompt(request.prompt)

    async def event_generator():
        """Yield SSE events as tokens are generated."""
        start_time = time.time()
        total_tokens = 0

        # Stream tokens from the model
        for output in llm(
            formatted_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop=["</s>", "\n\n\n"],
            echo=False,
            stream=True,
        ):
            token = output["choices"][0]["text"]
            total_tokens += 1

            # Send token as SSE event
            import json
            event_data = json.dumps({"token": token, "index": total_tokens})
            yield f"data: {event_data}\n\n"

            # Small delay to prevent overwhelming the client
            await asyncio.sleep(0.01)

        # Send final event with metadata
        latency_ms = (time.time() - start_time) * 1000
        done_data = json.dumps({
            "done": True,
            "total_tokens": total_tokens,
            "latency_ms": round(latency_ms, 1),
        })
        yield f"data: {done_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Run directly ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
