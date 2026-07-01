#!/usr/bin/env python3
"""
fetch_live_jobs.py — Fetch live jobs from JSearch and save them to
data/live_jobs.parquet WITHOUT touching job_meta.parquet.

New jobs are still embedded and merged into vector_index.zip so they
show up in search results. Metadata lives in a separate file that the
app loads alongside the main corpus.

Prerequisites:
  - JSEARCH_API_KEY must be set in your environment
  - vector_index.zip must already exist
    (built by: python scripts/build_preloaded_data.py --force)

Usage:
  JSEARCH_API_KEY="your_key" python scripts/fetch_live_jobs.py
  JSEARCH_API_KEY="your_key" python scripts/fetch_live_jobs.py --queries "data scientist" "ml engineer" --pages 5
  JSEARCH_API_KEY="your_key" python scripts/fetch_live_jobs.py --dry-run
  JSEARCH_API_KEY="your_key" python scripts/fetch_live_jobs.py --reset

Options:
  --queries   Role queries to send to JSearch (default: 5 data roles)
  --pages     Pages per query, 10 jobs per page (default: 3)
  --date      Freshness: all | today | 3days | week | month (default: week)
  --country   ISO country code (default: us)
  --dry-run   Fetch and preview without writing anything
  --reset     Wipe live_jobs.parquet and start fresh
"""

from __future__ import annotations

import os
import sys
import json
import time
import zipfile
import argparse
import logging
import tempfile
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("fetch_live_jobs")

LIVE_JOBS_FILE = PROJECT_ROOT / "data" / "live_jobs.parquet"

DEFAULT_QUERIES = [
    "data scientist",
    "machine learning engineer",
    "data analyst",
    "analytics engineer",
    "data engineer",
    "analyst",  "business", "finance", "consulting", "operations", "product", "marketing", "sales", "strategy", "research", "project", "management", "developer", "software", "engineer", "designer", "Supply Chain"
]


META_COLUMNS = [
    "Careerlevel", "Contracttype", "Department", "Name", "Worktype", "job_id", "company", "location", "city", "country", "remote", "seniority", "employment_type", "salary_min", "salary_max", "salary_midpoint", "description", "skills_extracted", "experience_required", "visa_possible", "date_posted", "recency_score", "source", "url", "job_text_clean"
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES, metavar="QUERY")
    p.add_argument("--pages", type=int, default=10)
    p.add_argument("--date", default="month",
                   choices=["all", "today", "3days", "week", "month"])
    p.add_argument("--country", default="us")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reset", action="store_true",
                   help="Delete live_jobs.parquet and start fresh")
    return p.parse_args()


def _existing_ids(meta_path: Path, live_path: Path) -> set:
    import pandas as pd
    ids = set()
    for p in [meta_path, live_path]:
        if p.exists():
            ids.update(pd.read_parquet(p, columns=["job_id"])["job_id"].tolist())
    log.info(f"Existing corpus: {len(ids):,} known job IDs")
    return ids


def _fetch(queries, pages, date, country):
    from src.ingest import fetch_multiple_queries
    log.info(f"Fetching: {queries}  pages={pages}  date={date}  country={country}")
    df = fetch_multiple_queries(queries=queries, pages_per_query=pages,
                                date_posted=date, country=country)
    if df.empty:
        log.warning("JSearch returned no results -- check your API key and quota.")
    else:
        log.info(f"Fetched {len(df):,} raw records")
    return df


def _clean(raw):
    from src.clean import clean_jobs
    log.info("Cleaning ...")
    df = clean_jobs(raw, save=False)
    df["source"] = "jsearch"
    df = df.drop_duplicates(subset=["job_id"]).reset_index(drop=True)
    log.info(f"After clean + dedup: {len(df):,} records")
    return df


def _dedup(new_df, known_ids):
    before = len(new_df)
    new_df = new_df[~new_df["job_id"].isin(known_ids)].reset_index(drop=True)
    log.info(f"Dedup: {before} -> {len(new_df):,} genuinely new jobs")
    return new_df


def _embed(new_df):
    from src.embeddings import embed, build_job_text
    if "job_text_clean" not in new_df.columns or new_df["job_text_clean"].str.strip().eq("").all():
        log.info("Building job_text_clean ...")
        new_df = new_df.copy()
        new_df["job_text_clean"] = [build_job_text(row) for _, row in new_df.iterrows()]
    texts = new_df["job_text_clean"].fillna("").tolist()
    log.info(f"Embedding {len(texts):,} jobs ...")
    t0 = time.time()
    vectors = embed(texts, batch_size=128, show_progress=True)
    log.info(f"  Done in {time.time()-t0:.1f}s  shape={vectors.shape}")
    return vectors, new_df


def _merge_vectors(new_vectors, new_ids, zip_path):
    import numpy as np
    log.info("Merging into vector_index.zip ...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("scale.json") as f:
            meta = json.load(f)
        with zf.open("embeddings_int8.npy") as f:
            old_q = np.load(f)
        with zf.open("job_ids.npy") as f:
            old_ids = np.load(f, allow_pickle=True).tolist()

    old_vecs  = old_q.astype(np.float32) * float(meta["scale"])
    all_vecs  = np.vstack([old_vecs, new_vectors.astype(np.float32)])
    all_ids   = old_ids + new_ids

    new_scale  = float(np.abs(all_vecs).max()) / 127.0
    combined_q = np.clip(np.round(all_vecs / new_scale), -127, 127).astype(np.int8)

    log.info(f"  Old: {len(old_ids):,} + New: {len(new_ids):,} = Total: {len(all_ids):,}")

    tmp_dir = Path(tempfile.mkdtemp())
    try:
        np.save(tmp_dir / "embeddings_int8.npy", combined_q)
        (tmp_dir / "scale.json").write_text(json.dumps({
            "scale": new_scale,
            "dim":   int(all_vecs.shape[1]),
            "count": int(all_vecs.shape[0]),
        }, indent=2))
        np.save(tmp_dir / "job_ids.npy", np.array(all_ids))

        tmp_zip = zip_path.with_suffix(".tmp.zip")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(tmp_dir / "embeddings_int8.npy", "embeddings_int8.npy")
            zf.write(tmp_dir / "scale.json",          "scale.json")
            zf.write(tmp_dir / "job_ids.npy",         "job_ids.npy")
        tmp_zip.replace(zip_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info(f"  vector_index.zip -> {zip_path.stat().st_size/1e6:.1f} MB")


def _save_live(new_df, live_path):
    import pandas as pd
    cols     = [c for c in META_COLUMNS if c in new_df.columns]
    new_rows = new_df[cols].copy()

    if live_path.exists():
        existing = pd.read_parquet(live_path)
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(subset=["job_id"]).reset_index(drop=True)
    else:
        combined = new_rows

    tmp = live_path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False, compression="snappy")
    tmp.replace(live_path)
    log.info(f"  live_jobs.parquet: {len(combined):,} total live jobs  ({live_path.stat().st_size/1e6:.1f} MB)")


def _maybe_rebuild_clusters():
    try:
        from src.embeddings import maybe_rebuild_clusters
        log.info("Checking cluster rebuild threshold ...")
        rebuilt = maybe_rebuild_clusters(force=False)
        log.info("  Clusters rebuilt" if rebuilt else "  Cluster rebuild not needed yet")
    except Exception as e:
        log.warning(f"  Cluster rebuild check failed (non-fatal): {e}")


def main() -> None:
    args = _parse_args()

    if not os.getenv("JSEARCH_API_KEY", ""):
        log.error(
            "JSEARCH_API_KEY not set.\n"
            "Run as:  JSEARCH_API_KEY='your_key' python scripts/fetch_live_jobs.py"
        )
        sys.exit(1)

    data_dir  = PROJECT_ROOT / "data"
    zip_path  = data_dir / "vector_index.zip"
    meta_path = data_dir / "job_meta.parquet"
    live_path = LIVE_JOBS_FILE

    if not zip_path.exists():
        log.error(
            "vector_index.zip not found.\n"
            "Build the base corpus first:\n"
            "  python scripts/build_preloaded_data.py --force"
        )
        sys.exit(1)

    if args.reset and live_path.exists():
        live_path.unlink()
        log.info("live_jobs.parquet deleted -- starting fresh")

    log.info("=" * 60)
    log.info("JobPilot -- Fetch Live Jobs (Offline)")
    log.info(f"  Queries : {args.queries}")
    log.info(f"  Pages   : {args.pages} (~{args.pages * 10} jobs/query)")
    log.info(f"  Date    : {args.date}")
    log.info(f"  Country : {args.country}")
    log.info(f"  Output  : data/live_jobs.parquet  (job_meta.parquet untouched)")
    log.info(f"  Dry run : {args.dry_run}")
    log.info("=" * 60 + "\n")

    known_ids = _existing_ids(meta_path, live_path)

    raw     = _fetch(args.queries, args.pages, args.date, args.country)
    if raw.empty:
        sys.exit(0)

    cleaned = _clean(raw)
    new_df  = _dedup(cleaned, known_ids)

    if new_df.empty:
        log.info("No new jobs after dedup -- already up to date.")
        sys.exit(0)

    if args.dry_run:
        print("\n" + "=" * 60)
        print(f"  DRY RUN -- {len(new_df):,} new jobs would be saved to live_jobs.parquet")
        print("=" * 60)
        cols = [c for c in ["title", "company", "location", "date_posted"] if c in new_df.columns]
        print(new_df[cols].head(20).to_string(index=False))
        print("=" * 60 + "\n")
        sys.exit(0)

    vectors, new_df = _embed(new_df)
    _merge_vectors(vectors, new_df["job_id"].tolist(), zip_path)
    _save_live(new_df, live_path)
    _maybe_rebuild_clusters()

    print()
    print("=" * 60)
    print(f"  Done -- {len(new_df):,} new jobs saved")
    print(f"      job_meta.parquet : unchanged")
    print(f"      live_jobs.parquet: {live_path.stat().st_size/1e6:.1f} MB")
    print(f"      vector_index.zip : {zip_path.stat().st_size/1e6:.1f} MB")
    print()
    print("  Restart the app to pick up the new data.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
