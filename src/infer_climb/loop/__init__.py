"""Multi-turn hill-climb loop: prompts, trajectory logging and the runner."""

from infer_climb.loop.method_prompt import (
    ParsedProposal,
    apply_patch,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.loop.providers import (
    AnthropicMessagesClient,
    GeminiGenerateContentClient,
)
from infer_climb.loop.runner import (
    HillClimbConfig,
    LLMClient,
    LLMResponse,
    MockLLMClient,
    OpenAICompatClient,
    run_hill_climb,
)
from infer_climb.loop.trajectory import TrajectoryLogger, TurnRecord, summarize_trajectory

__all__ = [
    "build_system_prompt",
    "format_turn_state",
    "parse_llm_response",
    "apply_patch",
    "ParsedProposal",
    "TurnRecord",
    "TrajectoryLogger",
    "summarize_trajectory",
    "LLMClient",
    "LLMResponse",
    "OpenAICompatClient",
    "AnthropicMessagesClient",
    "GeminiGenerateContentClient",
    "MockLLMClient",
    "HillClimbConfig",
    "run_hill_climb",
]
