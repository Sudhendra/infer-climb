"""Run KernelBench timing harnesses on cheap Modal GPUs (L4 by default).

Usage::

    with ModalKernelExecutor(gpu="L4") as ex:          # one ephemeral app for the whole run
        adapter = KernelBenchAdapter(jsonl_path=..., executor=ex)
        ...

    ModalKernelExecutor.deploy()                       # optional: `modal deploy`-style, once
    with ModalKernelExecutor(gpu="A10G", use_deployed=True) as ex:  # deployed fn, else ephemeral
        ...

One ``modal.App`` session (ephemeral ``app.run()`` or the deployed function) stays alive for
every evaluation the executor serves, and the container is kept warm between LLM turns
(``scaledown_window``), so 20 tasks x 5 turns do not cold-start 100 apps. Other GPU types reuse
the same function via ``Function.with_options(gpu=...)``.

Isolation: no ``modal.Secret`` is attached and the image carries no credentials, so the
container never sees an API key. The container has no network (``block_network``) and no
Modal API access (``restrict_modal_access``), and the harness itself runs in a child process
whose environment is rebuilt from a short allow-list (:func:`container_env`).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

import modal

from infer_climb.executors.local import run_harness_sources

APP_NAME = "infer-climb-kernel-eval"
FUNCTION_NAME = "modal_eval_kernel"
DEFAULT_GPU = "L4"
SUPPORTED_GPUS = ("T4", "L4", "A10G", "L40S", "A100", "A100-40GB", "A100-80GB", "H100")
DEFAULT_TIMEOUT_S = 180
CONTAINER_SLACK_S = 120  # container start, file writes and result transfer on top of the harness
WARM_CONTAINER_S = 30  # spin down 30s after each wave burst instead of idling across LLM sampling waves

CUDA_HOME = "/usr/local/cuda"
TORCH_EXTENSIONS_DIR = "/tmp/torch_ext"
TRITON_CACHE_DIR = "/tmp/triton_cache"

# nvcc + g++ (build-essential) + ninja + torch (cu124 wheels, which pull in the matching triton):
# enough for both Triton kernels and torch.utils.cpp_extension.load_inline CUDA kernels.
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.6.0", "triton", index_url="https://download.pytorch.org/whl/cu124")
    # ninja for load_inline; the rest are infer_climb's own deps, needed to import this module.
    .pip_install("ninja", "numpy", "pydantic>=2.7", "httpx>=0.27", "typer>=0.12", "rich>=13.7")
    .env({"CUDA_HOME": CUDA_HOME, "TORCH_EXTENSIONS_DIR": TORCH_EXTENSIONS_DIR, "TRITON_CACHE_DIR": TRITON_CACHE_DIR})
    .add_local_python_source("infer_climb")
)

app = modal.App(APP_NAME)

_CONTAINER_ENV_KEYS = ("PATH", "HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "CUDA_HOME")


def container_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The harness child's whole environment: an allow-list plus fixed compiler cache dirs."""
    environ = os.environ if environ is None else environ
    env = {k: environ[k] for k in _CONTAINER_ENV_KEYS if environ.get(k)}
    cuda_home = env.setdefault("CUDA_HOME", CUDA_HOME)
    path = env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    if f"{cuda_home}/bin" not in path.split(os.pathsep):
        path = f"{cuda_home}/bin{os.pathsep}{path}"  # nvcc for load_inline
    env["PATH"] = path
    env.setdefault("HOME", "/tmp")
    env["TORCH_EXTENSIONS_DIR"] = TORCH_EXTENSIONS_DIR
    env["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR
    return env


@app.function(
    image=image,
    gpu=DEFAULT_GPU,
    cpu=2.0,
    memory=8192,
    timeout=DEFAULT_TIMEOUT_S + CONTAINER_SLACK_S,
    scaledown_window=WARM_CONTAINER_S,
    block_network=True,
    restrict_modal_access=True,
)
def modal_eval_kernel(
    harness_src: str, base_src: str, cand_src: str, nonce: str, timeout_s: float, ref_src: str
) -> dict[str, Any]:
    """Container side: run the harness in a fresh temp dir; the nonce is kept for the caller to check."""
    return run_harness_sources(
        harness_src, base_src, cand_src, nonce, timeout_s,
        ref_src=ref_src, python=sys.executable, env=container_env(), keep_nonce=True,
    )


def normalize_gpu(gpu: str) -> str:
    name = gpu.strip().upper()
    if name not in SUPPORTED_GPUS:
        raise ValueError(f"unsupported Modal GPU {gpu!r}; choose one of {', '.join(SUPPORTED_GPUS)}")
    return name


class ModalKernelExecutor:
    """A :class:`~infer_climb.executors.local.KernelExecutor` backed by a Modal GPU function."""

    def __init__(
        self,
        gpu: str = DEFAULT_GPU,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        *,
        use_deployed: bool = False,
        show_output: bool = True,
    ) -> None:
        self.gpu = normalize_gpu(gpu)
        self.timeout_s = int(timeout_s)
        self.use_deployed = use_deployed
        self.show_output = show_output
        self.mode: str | None = None  # "ephemeral" | "deployed" once started
        self._fn: Any = None
        self._contexts: list[Any] = []

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self) -> ModalKernelExecutor:
        if self.use_deployed:
            self.deploy_or_run()
        else:
            self.run()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _configure(self, fn: Any) -> Any:
        # Container timeout covers the harness timeout plus start-up; the GPU is chosen per executor.
        return fn.with_options(gpu=self.gpu, timeout=self.timeout_s + CONTAINER_SLACK_S)

    def run(self) -> ModalKernelExecutor:
        """Start one ephemeral app session that serves every call until :meth:`close`."""
        if self._fn is not None:
            return self
        try:
            if self.show_output:
                self._enter(modal.enable_output())
            self._enter(app.run())
            self._fn = self._configure(modal_eval_kernel)
        except BaseException:
            self.close()
            raise
        self.mode = "ephemeral"
        return self

    def deploy_or_run(self) -> ModalKernelExecutor:
        """Use the deployed ``modal_eval_kernel`` if it exists, else fall back to :meth:`run`."""
        if self._fn is not None:
            return self
        try:
            fn = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
            fn.hydrate()
        except modal.exception.NotFoundError:
            return self.run()
        self._fn = self._configure(fn)
        self.mode = "deployed"
        return self

    @staticmethod
    def deploy() -> None:
        """Deploy the app so later runs can attach with ``use_deployed=True`` (no per-run build)."""
        with modal.enable_output():
            app.deploy(name=APP_NAME)

    def _enter(self, ctx: Any) -> None:
        ctx.__enter__()
        self._contexts.append(ctx)

    def close(self) -> None:
        self._fn, self.mode = None, None
        while self._contexts:
            self._contexts.pop().__exit__(None, None, None)

    # ------------------------------------------------------------------ evaluation

    def __call__(
        self,
        harness_src: str,
        base_src: str,
        cand_src: str,
        nonce: str,
        timeout_s: float | None = None,
        *,
        ref_src: str,
    ) -> dict[str, Any]:
        if self._fn is None:
            raise RuntimeError(
                "ModalKernelExecutor is not started: use `with ModalKernelExecutor(...) as ex:` "
                "or call .run() / .deploy_or_run() first"
            )
        # The container's own timeout is fixed at start-up, so the harness may not outlive it.
        budget = min(float(timeout_s), self.timeout_s) if timeout_s else self.timeout_s
        result = self._fn.remote(harness_src, base_src, cand_src, nonce, budget, ref_src)
        if not isinstance(result, dict) or result.pop("nonce", None) != nonce:
            raise RuntimeError("Modal harness returned a result without the expected nonce")
        result.setdefault("modal_gpu", self.gpu)
        return result
