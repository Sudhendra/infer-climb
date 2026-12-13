from __future__ import annotations

from datetime import UTC, datetime, timedelta
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "download_tinker_checkpoint.py"
    spec = importlib.util.spec_from_file_location("download_tinker_checkpoint", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DoneFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


def test_print_urls_external_checkpoint_directly() -> None:
    mod = _load_module()
    calls: list[tuple[str, str]] = []

    class FakeRestClient:
        def get_external_weights_urls(self, tinker_path: str):
            calls.append(("get_urls", tinker_path))
            return _DoneFuture(
                SimpleNamespace(
                    urls={
                        "adapter_config.json": "https://example.invalid/adapter_config.json",
                        "adapter_model.safetensors": "https://example.invalid/adapter_model.safetensors",
                    },
                    expires=datetime.now(UTC) + timedelta(hours=1),
                )
            )

    ext_uri = "tinker://run-123:train:0/external_weights/rl-final"
    out = mod.download_checkpoint(ext_uri, print_urls=True, rest_client=FakeRestClient())
    assert out["external_path"] == ext_uri
    assert out["file_count"] == 2
    assert out["files"] == ["adapter_config.json", "adapter_model.safetensors"]
    assert out["kept_export"] is True
    assert calls == [("get_urls", ext_uri)]


def test_print_urls_sampler_checkpoint_exports_and_cleans_up() -> None:
    mod = _load_module()
    events: list[str] = []

    class FakeTrainingClient:
        def save_weights_external(self, name: str, ttl_seconds: int | None = None):
            events.append(f"save_external:{name}:{ttl_seconds}")
            return _DoneFuture(
                SimpleNamespace(path="tinker://tmp-run:train:0/external_weights/export-download")
            )

    class FakeServiceClient:
        def create_training_client_from_state(self, path: str, user_metadata=None):
            events.append(f"load_state:{path}")
            return _DoneFuture(FakeTrainingClient())

        def close(self, status: str):
            events.append(f"close:{status}")
            return _DoneFuture(None)

    class FakeRestClient:
        def get_external_weights_urls(self, path: str):
            events.append(f"get_urls:{path}")
            return _DoneFuture(
                SimpleNamespace(
                    urls={"adapter_config.json": "https://example.invalid/cfg"},
                    expires=datetime.now(UTC) + timedelta(hours=1),
                )
            )

        def set_checkpoint_ttl_from_tinker_path(self, path: str, ttl: int):
            events.append(f"set_ttl:{ttl}")
            return _DoneFuture(None)

        def delete_checkpoint_from_tinker_path(self, path: str):
            events.append(f"delete:{path}")
            return _DoneFuture(None)

    sampler_uri = "tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final"
    out = mod.download_checkpoint(
        sampler_uri,
        print_urls=True,
        rest_client=FakeRestClient(),
        service_client_factory=FakeServiceClient,
    )
    assert out["file_count"] == 1
    assert out["kept_export"] is False
    assert events == [
        f"load_state:{sampler_uri}",
        "save_external:export-download:3600",
        "get_urls:tinker://tmp-run:train:0/external_weights/export-download",
        "set_ttl:3600",
        "delete:tinker://tmp-run:train:0/external_weights/export-download",
        "close:success",
    ]


def test_safe_dest_blocks_traversal(tmp_path: Path) -> None:
    mod = _load_module()
    with pytest.raises(ValueError, match="unsafe checkpoint path"):
        mod._safe_dest(tmp_path, "../escape.bin")
