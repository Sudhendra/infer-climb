#!/usr/bin/env python3
"""Download Hugging Face PEFT LoRA adapter weights from a Tinker checkpoint URI.

Supports external weights checkpoints directly via ``RestClient.get_external_weights_urls``,
and transparently exports ``sampler_weights`` or ``weights`` checkpoints into a temporary
external-weights checkpoint (cleaned up automatically unless ``--keep-export`` is passed).

Examples:
    # Dry run: resolve and print signed file URLs without downloading weights
    export TINKER_API_KEY=...
    python scripts/download_tinker_checkpoint.py \\
      --tinker-path tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final \\
      --print-urls

    # Download PEFT adapter files into a local directory
    python scripts/download_tinker_checkpoint.py \\
      --tinker-path tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final \\
      --out-dir artifacts/infer-climb-inkling2s-v4-ceiling
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Any, Iterator
import urllib.request


DEFAULT_EXPORT_TTL_SECONDS = 3600
CHUNK_BYTES = 1024 * 1024


def _parse_checkpoint_type(tinker_path: str) -> str:
    """Return Tinker checkpoint kind ('external', 'sampler', or 'training')."""
    import tinker

    parsed = tinker.ParsedCheckpointTinkerPath.from_tinker_path(tinker_path)
    return str(parsed.checkpoint_type)


@contextmanager
def resolve_external_weights_path(
    rest_client: Any,
    tinker_path: str,
    *,
    export_name: str = "export-download",
    ttl_seconds: int = DEFAULT_EXPORT_TTL_SECONDS,
    keep_export: bool = False,
    service_client_factory: Any | None = None,
) -> Iterator[tuple[str, bool]]:
    """Yield ``(external_tinker_path, is_temporary)`` for any Tinker checkpoint URI."""
    ckpt_type = _parse_checkpoint_type(tinker_path)
    if ckpt_type == "external":
        yield tinker_path, False
        return

    import tinker

    sc_factory = service_client_factory or tinker.ServiceClient
    service_client = sc_factory()
    status = "errored"
    export_path: str | None = None
    try:
        print(
            f"[tinker] exporting {ckpt_type} checkpoint as external PEFT weights: {tinker_path}",
            file=sys.stderr,
        )
        tc = service_client.create_training_client_from_state(
            tinker_path,
            user_metadata={"created_by": "infer-climb download_tinker_checkpoint.py"},
        ).result()
        export_path = tc.save_weights_external(export_name, ttl_seconds=ttl_seconds).result().path
        print(f"[tinker] external export ready: {export_path}", file=sys.stderr)
        yield export_path, not keep_export
        status = "success"
    finally:
        if export_path and not keep_export:
            try:
                rest_client.delete_checkpoint_from_tinker_path(export_path).result()
                print(f"[tinker] cleaned up temporary export: {export_path}", file=sys.stderr)
            except Exception as exc:
                print(
                    f"[tinker] warning: failed to delete temporary export {export_path}: {exc}",
                    file=sys.stderr,
                )
        try:
            service_client.close(status).result()
        except Exception as exc:
            print(f"[tinker] warning: failed to close export session: {exc}", file=sys.stderr)


def fetch_signed_urls(
    rest_client: Any,
    external_tinker_path: str,
    *,
    renew_ttl_seconds: int | None = None,
) -> tuple[dict[str, str], datetime | None]:
    """Fetch per-file signed download URLs for an external weights checkpoint."""
    response = rest_client.get_external_weights_urls(external_tinker_path).result()
    if renew_ttl_seconds is not None:
        rest_client.set_checkpoint_ttl_from_tinker_path(
            external_tinker_path, renew_ttl_seconds
        ).result()
    urls = dict(response.urls)
    if not urls:
        raise RuntimeError(f"No files returned for external weights checkpoint: {external_tinker_path}")
    return urls, getattr(response, "expires", None)


def _safe_dest(out_dir: Path, rel_name: str) -> Path:
    base = out_dir.resolve()
    dest = (out_dir / rel_name).resolve()
    if not dest.is_relative_to(base):
        raise ValueError(f"Refusing unsafe checkpoint path outside out_dir: {rel_name}")
    return dest


def _download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    received = 0
    with urllib.request.urlopen(url, timeout=120) as resp:
        content_length = resp.headers.get("Content-Length")
        expected = int(content_length) if content_length is not None else None
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                fh.write(chunk)
                received += len(chunk)
    if expected is not None and received != expected:
        raise RuntimeError(f"Incomplete download for {dest.name}: {received} of {expected} bytes")
    return received


def _maybe_extract_tar(archive_path: Path, out_dir: Path) -> None:
    if not (archive_path.name.endswith(".tar") or archive_path.name.endswith(".tar.gz") or archive_path.name.endswith(".tgz")):
        return
    base = out_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (out_dir / member.name).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f"Refusing unsafe tar member outside out_dir: {member.name}")
        tf.extractall(out_dir)


def download_checkpoint(
    tinker_path: str,
    *,
    out_dir: Path | None = None,
    print_urls: bool = False,
    export_name: str = "export-download",
    ttl_seconds: int = DEFAULT_EXPORT_TTL_SECONDS,
    keep_export: bool = False,
    rest_client: Any | None = None,
    service_client_factory: Any | None = None,
) -> dict[str, Any]:
    """Resolve signed URLs and optionally download a Tinker checkpoint into ``out_dir``."""
    if not print_urls and out_dir is None:
        raise ValueError("Provide --out-dir unless --print-urls is set.")

    if rest_client is None:
        import tinker

        rest_client = tinker.RestClient()

    with resolve_external_weights_path(
        rest_client,
        tinker_path,
        export_name=export_name,
        ttl_seconds=ttl_seconds,
        keep_export=keep_export,
        service_client_factory=service_client_factory,
    ) as (external_path, is_temp):
        renew_ttl = ttl_seconds if is_temp else None
        urls, expires = fetch_signed_urls(rest_client, external_path, renew_ttl_seconds=renew_ttl)

        if print_urls:
            return {
                "tinker_path": tinker_path,
                "external_path": external_path,
                "kept_export": not is_temp,
                "expires": expires.isoformat() if isinstance(expires, datetime) else None,
                "file_count": len(urls),
                "files": sorted(urls.keys()),
                "urls": urls,
            }

        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        downloaded_files: list[str] = []
        for name in sorted(urls.keys()):
            if isinstance(expires, datetime) and datetime.now(UTC) >= expires - timedelta(minutes=5):
                urls, expires = fetch_signed_urls(rest_client, external_path, renew_ttl_seconds=renew_ttl)
            dest = _safe_dest(out_dir, name)
            nbytes = _download_file(urls[name], dest)
            _maybe_extract_tar(dest, out_dir)
            total_bytes += nbytes
            downloaded_files.append(name)
            print(f"[download] {name} ({nbytes:,} bytes)", file=sys.stderr)

        return {
            "tinker_path": tinker_path,
            "external_path": external_path,
            "kept_export": not is_temp,
            "out_dir": str(out_dir),
            "file_count": len(downloaded_files),
            "files": downloaded_files,
            "total_bytes": total_bytes,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download LoRA adapter weights from a Tinker checkpoint URI."
    )
    parser.add_argument(
        "--tinker-path",
        required=True,
        help="Tinker checkpoint URI (e.g. tinker://<run-id>/sampler_weights/rl-final).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for downloaded adapter files.",
    )
    parser.add_argument(
        "--print-urls",
        action="store_true",
        help="Dry run: resolve and print signed download URLs as JSON without downloading.",
    )
    parser.add_argument(
        "--export-name",
        default="export-download",
        help="Name for temporary external_weights export when given a sampler/training checkpoint.",
    )
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=DEFAULT_EXPORT_TTL_SECONDS,
        help="TTL (seconds) for temporary external_weights export (default: 3600).",
    )
    parser.add_argument(
        "--keep-export",
        action="store_true",
        help="Keep the external_weights checkpoint instead of deleting it after resolving/downloading.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.environ.get("TINKER_API_KEY") and not Path.home().joinpath(".tinker", "credentials.json").exists():
        print("Error: set TINKER_API_KEY or run `tinker auth login` first.", file=sys.stderr)
        return 2
    result = download_checkpoint(
        args.tinker_path,
        out_dir=args.out_dir,
        print_urls=args.print_urls,
        export_name=args.export_name,
        ttl_seconds=args.ttl_seconds,
        keep_export=args.keep_export,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
