"""infer-climb: noise-aware, anti-hacked hill-climbing harness for inference and kernel optimization."""

from infer_climb.benchmarks import (
    BenchmarkAdapter,
    MockBenchmarkAdapter,
    TaskSpec,
    TrapCase,
    TrapEvalReport,
    load_trap_suite,
    run_trap_eval,
    score_trap_predictions,
)
from infer_climb.loop import (
    AnthropicMessagesClient,
    GeminiGenerateContentClient,
    HillClimbConfig,
    LLMClient,
    MockLLMClient,
    OpenAICompatClient,
    TrajectoryLogger,
    TurnRecord,
    build_system_prompt,
    format_turn_state,
    run_hill_climb,
    summarize_trajectory,
)
from infer_climb.tools import LxeKnowledgeBase, TechniqueHit, summarize_profile
from infer_climb.verifier import (
    StepVerdict,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "lint_patch",
    "evaluate_paired_ab",
    "check_exactness",
    "check_memory_gate",
    "compute_reward",
    "StepVerdict",
    "LxeKnowledgeBase",
    "TechniqueHit",
    "summarize_profile",
    "TaskSpec",
    "BenchmarkAdapter",
    "MockBenchmarkAdapter",
    "TrapCase",
    "TrapEvalReport",
    "load_trap_suite",
    "score_trap_predictions",
    "run_trap_eval",
    "build_system_prompt",
    "format_turn_state",
    "TurnRecord",
    "TrajectoryLogger",
    "summarize_trajectory",
    "LLMClient",
    "OpenAICompatClient",
    "AnthropicMessagesClient",
    "GeminiGenerateContentClient",
    "MockLLMClient",
    "HillClimbConfig",
    "run_hill_climb",
]
