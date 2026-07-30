"""Ingestion CLI.

python -m ingest --source data/knowledge
python -m ingest --source data/knowledge --recreate
python -m ingest --source data/knowledge --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.config import get_settings
from app.observability import configure_logging, get_logger
from app.rag.retriever import build_embeddings
from app.rag.store import VectorStore
from ingest.load import LoadedDocument, discover, load_document
from ingest.upsert import DocumentReport, IngestReport, ingest_document

log = get_logger(__name__)

MANIFEST_NAME = "manifest.json"


def _titles(source_dir: Path) -> dict[str, str]:
    manifest = source_dir / MANIFEST_NAME
    if not manifest.is_file():
        return {}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    entries = data.get("documents", data) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return {}
    return {
        str(e["filename"]): str(e.get("title", ""))
        for e in entries
        if isinstance(e, dict) and e.get("filename") and e.get("title")
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ingest")
    parser.add_argument("--source", type=Path, default=Path("data/knowledge"))
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    parser.add_argument(
        "--dry-run", action="store_true", help="plan only; no writes, no embedding calls"
    )
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    return parser.parse_args(argv)


def _print_report(report: IngestReport, elapsed: float, dry_run: bool) -> None:
    width = max((len(d.source) for d in report.documents), default=10)
    print(f"\n{'document'.ljust(width)}  pages  chunks  action")
    print("-" * (width + 26))
    for d in report.documents:
        print(f"{d.source.ljust(width)}  {d.pages:>5}  {d.chunks:>6}  {d.action}")

    tokens = sum(d.embedding_tokens for d in report.documents)
    print("-" * (width + 26))
    print(
        f"{len(report.documents)} documents, {report.total_chunks} chunks, "
        f"{report.skipped} skipped, ~{tokens} embedding tokens"
    )
    if not dry_run:
        print(f"collection now holds {report.total_points} points")
    print(f"completed in {elapsed:.1f}s{' (dry run, nothing written)' if dry_run else ''}")


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)

    source_dir: Path = args.source
    # ASYNC240: this is a one-shot CLI, not a request path; a blocking stat here
    # is simpler than pulling in an async filesystem layer.
    if not source_dir.is_dir():  # noqa: ASYNC240
        print(f"error: source directory not found: {source_dir}", file=sys.stderr)
        return 2

    paths = discover(source_dir)
    if not paths:
        print(f"error: no ingestible documents in {source_dir}", file=sys.stderr)
        return 2

    titles = _titles(source_dir)
    documents: list[LoadedDocument] = []
    for path in paths:
        try:
            documents.append(load_document(path, title=titles.get(path.name)))
        except Exception as exc:
            print(f"error: failed to load {path.name}: {exc}", file=sys.stderr)
            return 1

    store = VectorStore(settings)
    embeddings = build_embeddings(settings)
    started = time.perf_counter()

    try:
        if not args.dry_run:
            await store.create(recreate=args.recreate)

        reports: list[DocumentReport] = []
        for doc in documents:
            reports.append(
                await ingest_document(
                    doc,
                    store=store,
                    embeddings=embeddings,
                    settings=settings,
                    dry_run=args.dry_run,
                )
            )

        total_points = 0
        if not args.dry_run:
            await store.write_metadata(
                document_count=len(documents),
                chunk_count=sum(r.chunks for r in reports),
            )
            total_points = await store.count()
    finally:
        await store.aclose()

    report = IngestReport(documents=reports, total_points=total_points)
    _print_report(report, time.perf_counter() - started, args.dry_run)

    empty = [r.source for r in reports if r.chunks == 0]
    if empty:
        print(f"error: produced no chunks: {', '.join(empty)}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
