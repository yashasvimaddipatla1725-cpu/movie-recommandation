"""Stream official IMDb non-commercial datasets into data/movies.csv."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import zlib

import pandas as pd
import requests

DATASET_BASE_URL = "https://datasets.imdbws.com"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "movies.csv"
REQUIRED_COLUMNS = [
    "title",
    "genre",
    "year",
    "rating",
    "votes",
    "director",
    "language",
]
REQUEST_HEADERS = {
    "User-Agent": "MovieRecommendationApp/1.0 (+https://datasets.imdbws.com)",
}


def _report(
    progress_callback: Callable[[str], None] | None,
    message: str,
) -> None:
    """Emit progress updates to an optional callback or stdout."""
    if progress_callback is not None:
        progress_callback(message)
    else:
        print(message, flush=True)


def _stream_imdb_tsv(
    filename: str,
    target_first_col: set[bytes] | None = None,
) -> Iterator[tuple[dict[str, int], list[str]]]:
    """Stream an IMDb .tsv.gz file, skipping non-matching first-column IDs in bytes."""
    url = f"{DATASET_BASE_URL}/{filename}"
    with requests.get(
        url,
        headers=REQUEST_HEADERS,
        stream=True,
        timeout=(15, 120),
    ) as resp:
        resp.raise_for_status()
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        pending = b""
        header_parsed = False
        col_idx: dict[str, int] = {}

        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            buf = chunk
            while buf:
                data = pending + decompressor.decompress(buf)
                buf = b""
                if decompressor.eof and decompressor.unused_data:
                    buf = decompressor.unused_data
                    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)

                lines = data.split(b"\n")
                pending = lines.pop()
                for raw_line in lines:
                    if not header_parsed:
                        header_line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                        headers = header_line.split("\t")
                        col_idx = {name: idx for idx, name in enumerate(headers)}
                        header_parsed = True
                        continue

                    if not raw_line:
                        continue
                    if target_first_col is not None:
                        tab_pos = raw_line.find(b"\t")
                        if tab_pos == -1 or raw_line[:tab_pos] not in target_first_col:
                            continue

                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                    yield col_idx, line.split("\t")

        tail = pending + decompressor.flush()
        if not header_parsed:
            raise ValueError(f"Empty IMDb dataset file: {filename}")
        for raw_line in tail.split(b"\n"):
            if not raw_line:
                continue
            if target_first_col is not None:
                tab_pos = raw_line.find(b"\t")
                if tab_pos == -1 or raw_line[:tab_pos] not in target_first_col:
                    continue
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
            yield col_idx, line.split("\t")


def _fetch_ratings(min_votes: int) -> dict[str, tuple[float, int]]:
    """Load tconst -> (rating, votes) for titles meeting min_votes."""
    ratings: dict[str, tuple[float, int]] = {}
    for col_idx, row in _stream_imdb_tsv("title.ratings.tsv.gz"):
        if len(row) < 3:
            continue
        tconst = row[col_idx["tconst"]]
        votes_str = row[col_idx["numVotes"]]
        rating_str = row[col_idx["averageRating"]]
        if votes_str == "\\N" or rating_str == "\\N":
            continue
        try:
            votes = int(votes_str)
            if votes < min_votes:
                continue
            rating = float(rating_str)
        except ValueError:
            continue
        ratings[tconst] = (rating, votes)
    return ratings


def _fetch_movies_from_basics(
    ratings_map: dict[str, tuple[float, int]],
    target_tconsts_bytes: set[bytes],
    limit: int,
) -> list[dict[str, object]]:
    """Filter title.basics.tsv.gz for popular feature movies and keep top ranked."""
    candidates: list[dict[str, object]] = []
    for col_idx, row in _stream_imdb_tsv(
        "title.basics.tsv.gz",
        target_first_col=target_tconsts_bytes,
    ):
        if len(row) < 9:
            continue
        if row[col_idx["titleType"]] != "movie":
            continue
        if row[col_idx["isAdult"]] != "0":
            continue

        tconst = row[col_idx["tconst"]]
        title = row[col_idx["primaryTitle"]].strip()
        year_str = row[col_idx["startYear"]]
        genres_raw = row[col_idx["genres"]]
        if not title or year_str == "\\N" or genres_raw == "\\N":
            continue

        try:
            year = int(year_str)
        except ValueError:
            continue

        genres = "|".join(g.strip() for g in genres_raw.split(",") if g.strip())
        if not genres:
            genres = "Unknown"

        rating, votes = ratings_map[tconst]
        candidates.append(
            {
                "tconst": tconst,
                "title": title,
                "genre": genres,
                "year": year,
                "rating": round(max(0.0, min(10.0, rating)), 1),
                "votes": votes,
            }
        )

    candidates.sort(key=lambda item: (item["rating"], item["votes"]), reverse=True)

    seen_titles: set[str] = set()
    selected: list[dict[str, object]] = []
    for item in candidates:
        title_key = str(item["title"]).casefold()
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        selected.append(item)
        if len(selected) >= limit:
            break

    return selected


def _fetch_crew_for_tconsts(target_tconsts_bytes: set[bytes]) -> dict[str, list[str]]:
    """Load director nconsts for candidate tconsts from title.crew.tsv.gz."""
    tconst_to_nconsts: dict[str, list[str]] = {}
    for col_idx, row in _stream_imdb_tsv(
        "title.crew.tsv.gz",
        target_first_col=target_tconsts_bytes,
    ):
        if len(row) < 2:
            continue
        tconst = row[col_idx["tconst"]]
        directors_raw = row[col_idx["directors"]]
        if directors_raw == "\\N" or not directors_raw:
            continue
        nconsts = [n.strip() for n in directors_raw.split(",") if n.strip()][:2]
        if nconsts:
            tconst_to_nconsts[tconst] = nconsts
    return tconst_to_nconsts


def _fetch_director_names(needed_nconsts: set[str]) -> dict[str, str]:
    """Resolve director primaryName values from name.basics.tsv.gz."""
    if not needed_nconsts:
        return {}
    needed_bytes = {n.encode("ascii") for n in needed_nconsts}
    nconst_to_name: dict[str, str] = {}
    for col_idx, row in _stream_imdb_tsv(
        "name.basics.tsv.gz",
        target_first_col=needed_bytes,
    ):
        if len(row) < 2:
            continue
        nconst = row[col_idx["nconst"]]
        name = row[col_idx["primaryName"]].strip()
        if name and name != "\\N":
            nconst_to_name[nconst] = name
        if len(nconst_to_name) >= len(needed_nconsts):
            break
    return nconst_to_name


def sync_imdb_dataset(
    output_path: Path | str | None = None,
    min_votes: int = 50000,
    limit: int = 1000,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Download official IMDb TSV.GZ datasets and export top movies to CSV."""
    target_path = Path(output_path) if output_path is not None else DEFAULT_OUTPUT_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    _report(progress_callback, "Streaming IMDb ratings (title.ratings.tsv.gz)...")
    ratings_map = _fetch_ratings(min_votes=min_votes)
    if not ratings_map:
        raise ValueError("No IMDb titles matched the minimum vote threshold.")

    target_tconsts_bytes = {t.encode("ascii") for t in ratings_map}
    _report(
        progress_callback,
        f"Streaming basics & crew for {len(ratings_map):,} rated titles...",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        basics_future = pool.submit(
            _fetch_movies_from_basics, ratings_map, target_tconsts_bytes, limit
        )
        crew_future = pool.submit(_fetch_crew_for_tconsts, target_tconsts_bytes)
        movies = basics_future.result()
        tconst_to_nconsts = crew_future.result()

    if not movies:
        raise ValueError("No IMDb feature movies matched the filter criteria.")

    needed_nconsts: set[str] = set()
    for m in movies:
        needed_nconsts.update(tconst_to_nconsts.get(str(m["tconst"]), []))

    _report(
        progress_callback,
        f"Resolving {len(needed_nconsts):,} directors from name.basics.tsv.gz...",
    )
    nconst_to_name = _fetch_director_names(needed_nconsts)

    records = []
    for m in movies:
        nconsts = tconst_to_nconsts.get(str(m["tconst"]), [])
        names = [nconst_to_name[n] for n in nconsts if n in nconst_to_name]
        records.append(
            {
                "title": m["title"],
                "genre": m["genre"],
                "year": m["year"],
                "rating": m["rating"],
                "votes": m["votes"],
                "director": ", ".join(names) if names else "Unknown",
                "language": "English",
            }
        )

    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)
    tmp_path = target_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, target_path)

    _report(
        progress_callback,
        f"Saved {len(df):,} IMDb movies to {target_path}.",
    )
    return df


if __name__ == "__main__":
    sync_imdb_dataset()
