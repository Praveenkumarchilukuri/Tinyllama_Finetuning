"""
Pydantic models for API request and response schemas.

Defines the data models used by the FastAPI endpoints for
request validation and response serialization.
"""

from pydantic import BaseModel, Field
from typing import Optional


class GenerateRequest(BaseModel):
    """Request body for text generation endpoints.

    Attributes:
        prompt: The user's input prompt/question.
        max_tokens: Maximum number of tokens to generate.
        temperature: Controls randomness (0.0 = deterministic, 2.0 = very random).
        top_p: Nucleus sampling threshold (0.0-1.0).
        top_k: Top-k sampling (0 = disabled).
    """
    prompt: str = Field(
        ...,
        description="The input prompt to generate a response for",
        min_length=1,
        max_length=2048,
        examples=["Explain what machine learning is in simple terms."],
    )
    max_tokens: int = Field(
        default=256,
        description="Maximum number of tokens to generate",
        ge=1,
        le=2048,
    )
    temperature: float = Field(
        default=0.7,
        description="Sampling temperature (higher = more creative)",
        ge=0.0,
        le=2.0,
    )
    top_p: float = Field(
        default=0.9,
        description="Nucleus sampling probability threshold",
        ge=0.0,
        le=1.0,
    )
    top_k: int = Field(
        default=40,
        description="Top-k sampling (0 to disable)",
        ge=0,
    )


class GenerateResponse(BaseModel):
    """Response body for the standard /generate endpoint.

    Attributes:
        response: The generated text response.
        tokens_used: Number of tokens generated.
        latency_ms: Time taken for generation in milliseconds.
        model: Name of the model file used.
    """
    response: str = Field(
        ...,
        description="The generated text response",
    )
    tokens_used: int = Field(
        ...,
        description="Number of tokens generated",
    )
    latency_ms: float = Field(
        ...,
        description="Generation latency in milliseconds",
    )
    model: str = Field(
        ...,
        description="Name of the model used for generation",
    )


class HealthResponse(BaseModel):
    """Response body for the /health endpoint.

    Attributes:
        status: Current health status of the API.
        model_loaded: Whether the GGUF model is loaded and ready.
        model_path: Path to the loaded model file.
    """
    status: str = Field(
        ...,
        description="API health status",
        examples=["healthy"],
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the model is loaded and ready for inference",
    )
    model_path: Optional[str] = Field(
        default=None,
        description="Path to the currently loaded model file",
    )
