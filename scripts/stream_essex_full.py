"""
scripts/stream_essex_full.py
============================
Resumable Stream -> Extract -> Append -> Cleanup downloader for the full
University of Essex Apple Hyperspectral dataset (10.5526/ERDR-00000228).

Reuses `parse_hdr` and `extract_cube_apple_spectra` from
`scripts/02_build_essex_hyperspectral_dataset.py`, appends mean 204-band spectra
incrementally after every batch to `data/essex_full_204band.csv`, and deletes
each `.tar.gz` + unpacked cubes immediately to protect disk space.

Usage:
  python scripts/stream_essex_full.py --dry-run
  python scripts/stream_essex_full.py --balanced-per-season 5
  python scripts/stream_essex_full.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

EPRINT_URL = "https://researchdata.essex.ac.uk/id/eprint/228"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TMP_DIR = DATA_DIR / "tmp_essex_stream"
OUTPUT_CSV = DATA_DIR / "essex_full_204band.csv"
COMPLETED_LOG = DATA_DIR / "essex_completed_batches.txt"
URL_CACHE_JSON = DATA_DIR / "essex_tar_urls.json"
BUILDER_PATH = PROJECT_ROOT / "scripts" / "02_build_essex_hyperspectral_dataset.py"


def load_builder():
    """Import helper functions from 02_build_essex_hyperspectral_dataset.py."""
    spec = importlib.util.spec_from_file_location("essex_builder", BUILDER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_tar_urls(eprint_url: str = EPRINT_URL, max_retries: int = 5) -> list[tuple[str, str]]:
    """Scrape all .tar.gz batch URLs from the Essex eprint page (with local JSON cache & retries)."""
    if URL_CACHE_JSON.exists():
        cached = json.loads(URL_CACHE_JSON.read_text(encoding="utf-8"))
        if cached:
            return [(item[0], item[1]) for item in cached]

    resp = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(eprint_url, headers=HEADERS, timeout=(60, 120))
            resp.raise_for_status()
            break
        except requests.exceptions.RequestException as exc:
            if attempt == max_retries:
                raise
            wait_s = 5 * attempt
            print(f"Page fetch timed out ({type(exc).__name__}); retrying in {wait_s}s ({attempt}/{max_retries})...")
            time.sleep(wait_s)

    soup = BeautifulSoup(resp.text, "html.parser")

    seen = set()
    urls: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        full_url = urllib.parse.urljoin(eprint_url, a["href"])
        path_part = urllib.parse.urlparse(full_url).path
        if path_part.endswith(".tar.gz") and full_url not in seen:
            seen.add(full_url)
            name = urllib.parse.unquote(os.path.basename(path_part))
            urls.append((name, full_url))

    if urls:
        URL_CACHE_JSON.write_text(json.dumps(urls, indent=2), encoding="utf-8")
    return urls


def classify_season_bucket(filename: str) -> str:
    """Group batch filename into NZ2023, NZ2024, UK2024, or OTHER by date prefix."""
    m = re.match(r"^(\d{6})", filename)
    if not m:
        return "OTHER"
    ym = m.group(1)
    if ym.startswith("2023"):
        return "NZ2023"
    if ym in {"202403", "202404"}:
        return "NZ2024"
    if ym in {"202409", "202410"}:
        return "UK2024"
    return "OTHER"


def get_completed(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()
    return {
        line.strip()
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def mark_completed(log_path: Path, filename: str) -> None:
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(filename + "\n")


def download_with_progress(url: str, dest: Path, max_retries: int = 200) -> None:
    """Stream-download a .tar.gz file with HTTP Range resume and auto-retries."""
    part_path = Path(str(dest) + ".part")
    start = time.time()

    for attempt in range(1, max_retries + 1):
        downloaded = part_path.stat().st_size if part_path.exists() else 0
        headers = dict(HEADERS)
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:
                    # Range not satisfiable -> file already complete
                    break
                r.raise_for_status()

                # If server ignored Range and returned 200, restart from 0
                if downloaded > 0 and r.status_code == 200:
                    downloaded = 0
                    mode = "wb"
                else:
                    mode = "ab" if downloaded > 0 else "wb"

                content_len = int(r.headers.get("content-length", 0))
                total = downloaded + content_len if content_len > 0 else 0

                with open(part_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = 100.0 * downloaded / total
                            mb = downloaded / (1024 * 1024)
                            tot_mb = total / (1024 * 1024)
                            spd = mb / max(time.time() - start, 1e-3)
                            print(
                                f"  [{dest.name}] {mb:.1f}/{tot_mb:.1f} MB ({pct:.1f}%) - {spd:.2f} MB/s",
                                end="\r",
                                flush=True,
                            )
            # Completed cleanly
            break
        except (requests.exceptions.RequestException, OSError) as exc:
            if attempt == max_retries:
                raise
            wait_s = min(10, 2 + attempt // 10)
            print(
                f"\n  Connection dropped ({type(exc).__name__}); resuming in {wait_s}s "
                f"(attempt {attempt}/{max_retries})..."
            )
            time.sleep(wait_s)

    if part_path.exists():
        part_path.replace(dest)
    print(f"\n  Downloaded {dest.name} in {time.time() - start:.1f}s.")


def records_to_dataframe(records: list[dict], wavelengths) -> pd.DataFrame:
    rows = []
    for r in records:
        row = {
            "apple_id": r["apple_id"],
            "tray_number": r["tray_number"],
            "capture_id": r["capture_id"],
            "view": r["view"],
            "brix": r["brix"],
            "cultivar": r["cultivar"],
            "firmness": r["firmness"],
            "starch": r["starch"],
            "season": r["season"],
            "country": r["country"],
            "pixel_count": r["pixel_count"],
        }
        for i, val in enumerate(r["spectrum_mean"]):
            row[f"ch_{wavelengths[i]:.1f}nm"] = round(float(val), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def append_csv(df: pd.DataFrame, out_csv: Path) -> None:
    write_header = not out_csv.exists()
    df.to_csv(out_csv, mode="a", header=write_header, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Essex HSI batch streamer")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered .tar.gz batches per season and exit.",
    )
    parser.add_argument(
        "--balanced-per-season",
        type=int,
        default=0,
        help="Optional: process at most N batches per season bucket (0 = all).",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    tar_urls = fetch_tar_urls()
    completed = get_completed(COMPLETED_LOG)

    if args.balanced_per_season > 0:
        counts = {"NZ2023": 0, "NZ2024": 0, "UK2024": 0, "OTHER": 0}
        filtered = []
        for name, url in tar_urls:
            bucket = classify_season_bucket(name)
            if bucket == "OTHER":
                continue
            if counts[bucket] < args.balanced_per_season:
                filtered.append((name, url))
                counts[bucket] += 1
        tar_urls = filtered

    bucket_counts = {"NZ2023": 0, "NZ2024": 0, "UK2024": 0, "OTHER": 0}
    for name, _ in tar_urls:
        bucket_counts[classify_season_bucket(name)] += 1

    print(f"Discovered {len(tar_urls)} .tar.gz batches | Already completed: {len(completed)}")
    print("By season bucket:", bucket_counts)

    if args.dry_run:
        return

    builder = load_builder()
    wavelengths = None

    for idx, (tar_name, url) in enumerate(tar_urls, 1):
        if tar_name in completed:
            print(f"[{idx}/{len(tar_urls)}] Skipping completed: {tar_name}")
            continue

        tar_path = TMP_DIR / tar_name
        extract_dir = TMP_DIR / f"unpacked_{idx}"
        print(f"\n[{idx}/{len(tar_urls)}] Streaming {tar_name}...")

        try:
            download_with_progress(url, tar_path)
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            extract_dir.mkdir(parents=True, exist_ok=True)

            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=extract_dir, filter="data")

            # Find capture root folders regardless of archive nesting depth
            capture_dirs_set = set()
            for hdr in extract_dir.rglob("*.hdr"):
                if hdr.parent.name in {"results", "capture"}:
                    capture_dirs_set.add(hdr.parent.parent)
                else:
                    capture_dirs_set.add(hdr.parent)
            capture_dirs = sorted(capture_dirs_set)
            print(f"  Found {len(capture_dirs)} capture folders.")

            batch_records = []
            for c_dir in capture_dirs:
                hdrs = list(c_dir.glob("**/*.hdr"))
                if not hdrs:
                    continue
                if wavelengths is None:
                    _, _, _, wavelengths = builder.parse_hdr(hdrs[0])
                recs = builder.extract_cube_apple_spectra(c_dir, wavelengths)
                batch_records.extend(recs)

            if batch_records:
                df_batch = records_to_dataframe(batch_records, wavelengths)
                append_csv(df_batch, OUTPUT_CSV)
                print(
                    f"  Appended {len(df_batch)} apple views -> {OUTPUT_CSV.name}"
                )
            else:
                print("  Warning: 0 matching apple records extracted from this batch.")

            mark_completed(COMPLETED_LOG, tar_name)
        except KeyboardInterrupt:
            print("\nInterrupted by user. Progress saved up to previous batch.")
            sys.exit(130)
        finally:
            if tar_path.exists():
                tar_path.unlink(missing_ok=True)
            if extract_dir.exists():
                shutil.rmtree(extract_dir, ignore_errors=True)

    print(f"\nAll done! Master dataset: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
