"""Reproducible MiniRAG runner for the LiHuaWorld study.

Examples (run from the repository root, with .env filled in):
    python scripts/run_experiment.py index --limit-files 3
    python scripts/run_experiment.py query --mode mini --limit 5
    python scripts/run_experiment.py query --mode mini,naive,light

The runner intentionally indexes a whole document list in one call: the
upstream `ainsert` implementation re-runs entity extraction over every already
processed document on each call, so calling `insert` once per file would make
the official per-file loop quadratic in LLM calls.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv(ROOT / ".env", override=False)

from minirag import MiniRAG, QueryParam
from minirag.embeddings import OnnxMiniLM, make_embedding_func
from minirag.llm.api import OpenAICompatibleLLM

DEFAULT_DATA_DIR = ROOT / "dataset" / "LiHua-World" / "data"
DEFAULT_QA_PATH = ROOT / "dataset" / "LiHua-World" / "qa" / "query_set.csv"
VALID_MODES = {"mini", "light", "naive"}


def ensure_data_extracted(data_dir: Path) -> None:
    if any(data_dir.rglob("*.txt")):
        return
    for archive in sorted(data_dir.glob("*.zip")):
        print(f"[extract] {archive}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    if not any(data_dir.rglob("*.txt")):
        raise FileNotFoundError(f"No .txt files found under {data_dir}")


def read_documents(data_dir: Path, limit_files: int | None = None) -> list[tuple[str, str]]:
    ensure_data_extracted(data_dir)
    files = sorted(data_dir.rglob("*.txt"), key=lambda p: p.relative_to(data_dir).as_posix())
    if limit_files is not None:
        files = files[:limit_files]
    docs: list[tuple[str, str]] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")
        docs.append((path.relative_to(data_dir).as_posix(), text))
    return docs


def max_async_from_env(cli_value: int | None = None) -> int:
    if cli_value is not None:
        return cli_value
    return int(os.getenv("LLM_MAX_ASYNC", "4"))


def build_rag(
    working_dir: Path,
    usage_path: Path,
    tag: str,
    max_async: int | None = None,
) -> tuple[MiniRAG, OpenAICompatibleLLM]:
    extra_body = None
    thinking_env = os.getenv("LLM_ENABLE_THINKING")
    if thinking_env not in (None, ""):
        extra_body = {
            "enable_thinking": thinking_env.strip().lower() in ("1", "true", "yes")
        }
    llm = OpenAICompatibleLLM(
        tag=tag, usage_path=usage_path, extra_body=extra_body
    )
    embedder = OnnxMiniLM(
        model_dir=os.getenv("ONNX_MODEL_DIR", "models/all-MiniLM-L6-v2-onnx")
    )
    # MiniRAG calls dataclasses.asdict(self) during initialization, which
    # deep-copies the callable stored in `llm_model_func`. A bound callable
    # object would drag its AsyncOpenAI client (and its RLock) into deepcopy;
    # a plain async function is atomic for deepcopy, so wrap the backend here.
    async def llm_callable(*args, **kwargs):
        return await llm(*args, **kwargs)

    working_dir = Path(working_dir)
    # MiniRAG opens `<working_dir>/minirag.log` before it creates the directory
    # itself, so the caller must ensure it exists first.
    working_dir.mkdir(parents=True, exist_ok=True)
    rag = MiniRAG(
        working_dir=str(working_dir),
        llm_model_func=llm_callable,
        llm_model_name=llm.model,
        llm_model_max_token_size=6000,
        llm_model_max_async=max_async_from_env(max_async),
        embedding_func=make_embedding_func(embedder),
        enable_llm_cache=True,
    )
    return rag, llm


def print_usage(llm: OpenAICompatibleLLM) -> None:
    print("API usage:", json.dumps(llm.usage, ensure_ascii=False))


def cmd_index(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    docs = read_documents(data_dir, args.limit_files)
    if not docs:
        raise RuntimeError("No documents to index")
    total_chars = sum(len(text) for _, text in docs)
    print(f"Indexing {len(docs)} documents ({total_chars:,} chars) into {args.working_dir}")
    rag, llm = build_rag(
        Path(args.working_dir),
        Path(args.usage_path),
        tag="index",
        max_async=args.max_async,
    )
    started = time.perf_counter()
    # One batch avoids the upstream per-file re-extraction issue described above.
    asyncio.run(rag.ainsert([text for _, text in docs]))
    elapsed = time.perf_counter() - started
    print(f"Indexing finished in {elapsed:.1f}s")
    print_usage(llm)
    print("Working directory:", Path(args.working_dir).resolve())


def read_qa(path: Path, limit: int | None, qtype: str | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            row["question_id"] = str(i)
            rows.append(row)
    if qtype:
        rows = [row for row in rows if row.get("Type", "").lower() == qtype.lower()]
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("question_id") is not None and not record.get("error"):
                done.add(str(record["question_id"]))
    return done


def build_query_param(mode: str, top_k: int | None) -> QueryParam:
    query_param = QueryParam(mode=mode)
    if top_k is not None:
        query_param.top_k = top_k
    return query_param


def make_query_record(
    row: dict[str, str],
    mode: str,
    answer: str,
    latency: float,
    error: str | None,
    llm_model: str,
) -> dict[str, Any]:
    return {
        "question_id": row["question_id"],
        "mode": mode,
        "type": row.get("Type", ""),
        "question": row["Question"],
        "gold_answer": row.get("Gold Answer", ""),
        "evidence": row.get("Evidence", ""),
        "response": answer,
        "latency_s": round(latency, 3),
        "llm_model": llm_model,
        "error": error,
    }


def cmd_query(args: argparse.Namespace) -> None:
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    unknown = [m for m in modes if m not in VALID_MODES]
    if unknown:
        raise ValueError(f"Unknown mode(s): {unknown}; valid: {sorted(VALID_MODES)}")
    rows = read_qa(Path(args.qa_path), args.limit, args.type)
    working_dir = Path(args.working_dir)
    response_dir = Path(args.response_dir)
    response_dir.mkdir(parents=True, exist_ok=True)
    rag, llm = build_rag(
        working_dir,
        Path(args.usage_path),
        tag="query",
        max_async=args.max_async,
    )
    total_started = time.perf_counter()
    if args.concurrency <= 1:
        for mode in modes:
            out_path = response_dir / f"{working_dir.name}__{mode}.jsonl"
            done = load_done_ids(out_path)
            todo = [row for row in rows if row["question_id"] not in done]
            print(
                f"[{mode}] {len(rows)} requested, {len(done)} already done, {len(todo)} to run "
                f"-> {out_path}"
            )
            if not todo:
                continue
            with out_path.open("a", encoding="utf-8") as fh:
                for n, row in enumerate(todo, start=1):
                    started = time.perf_counter()
                    error = None
                    answer = ""
                    try:
                        answer = rag.query(
                            row["Question"],
                            param=build_query_param(mode, args.top_k),
                        )
                    except Exception as exc:  # keep the batch running; record the failure
                        error = f"{type(exc).__name__}: {exc}"
                        print(f"  ! error on q{row['question_id']}: {error}")
                    latency = time.perf_counter() - started
                    record = make_query_record(row, mode, answer, latency, error, llm.model)
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                    if n % 10 == 0 or n == len(todo):
                        print(f"  [{mode}] {n}/{len(todo)} done (last {latency:.1f}s)")
    else:
        async def run_async() -> None:
            for mode in modes:
                out_path = response_dir / f"{working_dir.name}__{mode}.jsonl"
                done = load_done_ids(out_path)
                todo = [row for row in rows if row["question_id"] not in done]
                print(
                    f"[{mode}] {len(rows)} requested, {len(done)} already done, {len(todo)} to run "
                    f"-> {out_path} (concurrency={args.concurrency})"
                )
                if not todo:
                    continue
                semaphore = asyncio.Semaphore(args.concurrency)
                write_lock = asyncio.Lock()
                counter = 0
                with out_path.open("a", encoding="utf-8") as fh:
                    async def worker(row: dict[str, str]) -> None:
                        nonlocal counter
                        async with semaphore:
                            started = time.perf_counter()
                            error = None
                            answer = ""
                            try:
                                answer = await rag.aquery(
                                    row["Question"],
                                    param=build_query_param(mode, args.top_k),
                                )
                            except Exception as exc:
                                error = f"{type(exc).__name__}: {exc}"
                                print(f"  ! error on q{row['question_id']}: {error}")
                            latency = time.perf_counter() - started
                            record = make_query_record(
                                row, mode, answer, latency, error, llm.model
                            )
                            async with write_lock:
                                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                                fh.flush()
                                counter += 1
                                if counter % 10 == 0 or counter == len(todo):
                                    print(
                                        f"  [{mode}] {counter}/{len(todo)} done "
                                        f"(last {latency:.1f}s)"
                                    )

                    await asyncio.gather(*(worker(row) for row in todo))

        asyncio.run(run_async())
    print(f"Query run finished in {time.perf_counter() - total_started:.1f}s")
    print_usage(llm)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniRAG LiHuaWorld experiment runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index LiHuaWorld documents")
    p_index.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_index.add_argument("--limit-files", type=int, default=None)
    p_index.add_argument("--working-dir", default="outputs/LiHuaWorld_qwen25_3b")
    p_index.add_argument("--usage-path", default="outputs/api_usage.jsonl")
    p_index.add_argument("--max-async", type=int, default=None)
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="query an existing index")
    p_query.add_argument("--qa-path", default=str(DEFAULT_QA_PATH))
    p_query.add_argument("--mode", default="mini", help="mini, naive, light (comma-separated)")
    p_query.add_argument("--limit", type=int, default=None)
    p_query.add_argument("--type", default=None, help="filter by Type: Single, Multi, Null")
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--working-dir", default="outputs/LiHuaWorld_qwen25_3b")
    p_query.add_argument("--response-dir", default="outputs/responses")
    p_query.add_argument("--usage-path", default="outputs/api_usage.jsonl")
    p_query.add_argument("--max-async", type=int, default=None)
    p_query.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="number of questions queried concurrently (default 1; 4 is a good tested choice)",
    )
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
