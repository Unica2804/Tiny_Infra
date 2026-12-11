from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the message sender (e.g., 'user', 'assistant')")
    content: str = Field(..., description="Content of the message")


class GenerationRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., description="List of messages for the conversation")
    max_new_tokens: int = Field(
        default=128, ge=1, le=2048, description="Maximum tokens to generate"
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    p_value: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Top-P nucleus sampling threshold"
    )
    top_k: int = Field(default=20, ge=0, description="Top-K token cutoff")
    stream: bool = Field(
        default=True, description="Whether to stream response via Server-Sent Events"
    )


class OpenAIChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    max_tokens: int | None = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False


class GenerationResponse(BaseModel):
    text: str
    tokens_generated: int
    prompt_tokens: int
    finish_reason: str


class ServerInfoResponse(BaseModel):
    model_name: str
    max_seq_len: int
    max_batch_size: int
