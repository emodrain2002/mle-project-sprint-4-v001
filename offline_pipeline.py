"""Reproduce the offline recommendation artifacts from the three source parquet files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3
import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from implicit.als import AlternatingLeastSquares
from scipy.sparse import coo_matrix
from sklearn.model_selection import train_test_split


CUTOFF = "2022-12-16"
RANDOM_STATE = 42
FEATURES = ["als_score", "log_popularity", "log_history_size"]
SOURCE_FILES = ("tracks.parquet", "catalog_names.parquet", "interactions.parquet")
RECOMMENDATION_FILES = (
    "top_popular.parquet",
    "personal_als.parquet",
    "similar.parquet",
    "recommendations.parquet",
)


def log(message: str) -> None:
    print(message, flush=True)


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    con.execute("SET memory_limit='6GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def require_source_files(data_dir: Path) -> None:
    missing = [name for name in SOURCE_FILES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source parquet files in {data_dir}: {missing}")


def prepare_data(con: duckdb.DuckDBPyConnection, data_dir: Path) -> tuple[Path, Path]:
    """Create cleaned items and typed events without loading all interactions into pandas."""
    require_source_files(data_dir)
    items_path = data_dir / "items.parquet"
    events_path = data_dir / "events.parquet"

    if items_path.is_file() and events_path.is_file():
        log(f"Reusing prepared files: {items_path} and {events_path}")
        return items_path, events_path
    if items_path.exists() or events_path.exists():
        raise RuntimeError(
            "Prepared data is incomplete: remove the remaining generated items/events file "
            "or restore both files before rerunning"
        )

    con.execute(
        f"""
        COPY (
            WITH valid_genres AS (
                SELECT list(id) AS ids
                FROM read_parquet('{data_dir / "catalog_names.parquet"}')
                WHERE type = 'genre'
            )
            SELECT
                CAST(track_id AS BIGINT) AS track_id,
                albums,
                artists,
                list_filter(genres, x -> list_contains(valid_genres.ids, x)) AS genres
            FROM read_parquet('{data_dir / "tracks.parquet"}'), valid_genres
        ) TO '{items_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(user_id AS BIGINT) AS user_id,
                CAST(track_id AS BIGINT) AS track_id,
                CAST(track_seq AS INTEGER) AS track_seq,
                started_at
            FROM read_parquet('{data_dir / "interactions.parquet"}')
        ) TO '{events_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return items_path, events_path


def calculate_eda(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path,
    items_path: Path,
    events_path: Path,
) -> dict:
    """Calculate every value shown in EDA directly from source/prepared data."""
    quality = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            count(*) FILTER (WHERE track_id IS NULL) AS null_id,
            count(*) FILTER (WHERE len(artists) = 0) AS empty_artists,
            count(*) FILTER (WHERE len(albums) = 0) AS empty_albums,
            count(*) FILTER (WHERE len(genres) = 0) AS empty_genres
        FROM read_parquet('{data_dir / "tracks.parquet"}')
        """
    ).fetchone()
    unknown_references = con.execute(
        f"""
        WITH valid AS (
            SELECT type, id
            FROM read_parquet('{data_dir / "catalog_names.parquet"}')
            WHERE type IN ('artist', 'album', 'genre')
        ), track_refs AS (
            SELECT 'artist' AS type, unnest(artists) AS id
            FROM read_parquet('{data_dir / "tracks.parquet"}')
            UNION ALL
            SELECT 'album' AS type, unnest(albums) AS id
            FROM read_parquet('{data_dir / "tracks.parquet"}')
            UNION ALL
            SELECT 'genre' AS type, unnest(genres) AS id
            FROM read_parquet('{data_dir / "tracks.parquet"}')
        )
        SELECT r.type, count(*) AS missing_references
        FROM track_refs r
        LEFT JOIN valid v USING (type, id)
        WHERE v.id IS NULL
        GROUP BY r.type
        """
    ).fetchdf()
    unknown_by_type = {
        str(row.type): int(row.missing_references)
        for row in unknown_references.itertuples(index=False)
    }
    missing_interaction_tracks = con.execute(
        f"""
        SELECT count(*)
        FROM (
            SELECT DISTINCT track_id FROM read_parquet('{events_path}')
            EXCEPT
            SELECT track_id FROM read_parquet('{items_path}')
        )
        """
    ).fetchone()[0]

    listen_distribution = con.execute(
        f"""
        WITH per_user AS (
            SELECT user_id, count(*) AS plays
            FROM read_parquet('{events_path}')
            GROUP BY user_id
        )
        SELECT
            min(plays),
            quantile_cont(plays, 0.5),
            quantile_cont(plays, 0.9),
            quantile_cont(plays, 0.99),
            max(plays)
        FROM per_user
        """
    ).fetchone()

    top_tracks = con.execute(
        f"""
        WITH popularity AS (
            SELECT track_id, count(*) AS plays
            FROM read_parquet('{events_path}')
            GROUP BY track_id
            ORDER BY plays DESC, track_id
            LIMIT 10
        )
        SELECT p.track_id, n.name, p.plays
        FROM popularity p
        LEFT JOIN read_parquet('{data_dir / "catalog_names.parquet"}') n
          ON p.track_id = n.id AND n.type = 'track'
        ORDER BY p.plays DESC, p.track_id
        """
    ).fetchdf()

    top_genres = con.execute(
        f"""
        WITH track_popularity AS (
            SELECT track_id, count(*) AS plays
            FROM read_parquet('{events_path}')
            GROUP BY track_id
        ), genre_popularity AS (
            SELECT genre.genre_id, sum(p.plays) AS plays
            FROM read_parquet('{items_path}') i
            JOIN track_popularity p USING (track_id),
                 unnest(i.genres) AS genre(genre_id)
            GROUP BY genre.genre_id
            ORDER BY plays DESC, genre.genre_id
            LIMIT 10
        )
        SELECT g.genre_id, n.name, g.plays
        FROM genre_popularity g
        LEFT JOIN read_parquet('{data_dir / "catalog_names.parquet"}') n
          ON g.genre_id = n.id AND n.type = 'genre'
        ORDER BY g.plays DESC, g.genre_id
        """
    ).fetchdf()
    unplayed = con.execute(
        f"""
        SELECT count(*)
        FROM read_parquet('{items_path}') i
        LEFT JOIN (SELECT DISTINCT track_id FROM read_parquet('{events_path}')) e USING (track_id)
        WHERE e.track_id IS NULL
        """
    ).fetchone()[0]

    return {
        "quality": {
            "tracks": {
                "rows": int(quality[0]),
                "null_id": int(quality[1]),
                "empty_artists": int(quality[2]),
                "empty_albums": int(quality[3]),
                "empty_genres": int(quality[4]),
            },
            "unknown_artist_references": unknown_by_type.get("artist", 0),
            "unknown_album_references": unknown_by_type.get("album", 0),
            "unknown_genre_references": unknown_by_type.get("genre", 0),
            "interaction_track_ids_missing_from_catalog": int(missing_interaction_tracks),
        },
        "listen_distribution": {
            "min": float(listen_distribution[0]),
            "p50": float(listen_distribution[1]),
            "p90": float(listen_distribution[2]),
            "p99": float(listen_distribution[3]),
            "max": float(listen_distribution[4]),
            "period": "all events",
            "unit": "interaction rows per user",
        },
        "top_tracks": top_tracks.to_dict(orient="records"),
        "top_genres": top_genres.to_dict(orient="records"),
        "genre_counting_rule": "one interaction is counted once for every genre assigned to its track",
        "unplayed_tracks": int(unplayed),
    }


def select_users_and_events(
    con: duckdb.DuckDBPyConnection,
    events_path: Path,
    sample_users: int,
    min_train_events: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select users using only pre-cutoff activity, then obtain their train and test events."""
    users = con.execute(
        f"""
        SELECT user_id, count(*) AS train_events
        FROM read_parquet('{events_path}')
        WHERE started_at < TIMESTAMP '{CUTOFF}'
        GROUP BY user_id
        HAVING count(*) >= {int(min_train_events)}
        ORDER BY hash(user_id), user_id
        LIMIT {int(sample_users)}
        """
    ).fetchdf()
    if users.empty:
        raise RuntimeError("No users satisfy the train-only activity rule")

    con.register("selected_users_df", users[["user_id"]])
    train_counts = con.execute(
        f"""
        SELECT e.user_id, e.track_id, count(*) AS weight
        FROM read_parquet('{events_path}') e
        JOIN selected_users_df u USING (user_id)
        WHERE e.started_at < TIMESTAMP '{CUTOFF}'
        GROUP BY e.user_id, e.track_id
        """
    ).fetchdf()
    test_events = con.execute(
        f"""
        SELECT e.user_id, e.track_id, e.started_at
        FROM read_parquet('{events_path}') e
        JOIN selected_users_df u USING (user_id)
        WHERE e.started_at >= TIMESTAMP '{CUTOFF}'
        """
    ).fetchdf()
    return users, train_counts, test_events


def global_popularity(
    con: duckdb.DuckDBPyConnection,
    events_path: Path,
) -> pd.DataFrame:
    """Calculate popularity over every train event, not only sampled ALS users."""
    return con.execute(
        f"""
        SELECT CAST(track_id AS BIGINT) AS track_id, count(*) AS popularity
        FROM read_parquet('{events_path}')
        WHERE started_at < TIMESTAMP '{CUTOFF}'
        GROUP BY track_id
        ORDER BY popularity DESC, track_id
        """
    ).fetchdf()


def fit_als(
    train_counts: pd.DataFrame,
) -> tuple[AlternatingLeastSquares, object, np.ndarray, np.ndarray]:
    user_ids = np.sort(train_counts["user_id"].unique().astype(np.int64))
    item_ids = np.sort(train_counts["track_id"].unique().astype(np.int64))
    user_index = {value: index for index, value in enumerate(user_ids)}
    item_index = {value: index for index, value in enumerate(item_ids)}
    rows = train_counts["user_id"].map(user_index).to_numpy()
    columns = train_counts["track_id"].map(item_index).to_numpy()
    values = np.log1p(train_counts["weight"].to_numpy(dtype=np.float32))
    user_item = coo_matrix(
        (values, (rows, columns)), shape=(len(user_ids), len(item_ids))
    ).tocsr()
    model = AlternatingLeastSquares(
        factors=32,
        regularization=0.05,
        iterations=12,
        random_state=RANDOM_STATE,
    )
    model.fit(user_item, show_progress=False)
    return model, user_item, user_ids, item_ids


def personal_recommendations(
    model: AlternatingLeastSquares,
    user_item,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    count: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    for user_position, user_id in enumerate(user_ids):
        item_positions, scores = model.recommend(
            user_position,
            user_item[user_position],
            N=count,
            filter_already_liked_items=True,
        )
        for rank, (item_position, score) in enumerate(zip(item_positions, scores), start=1):
            rows.append(
                {
                    "user_id": int(user_id),
                    "track_id": int(item_ids[item_position]),
                    "score": float(score),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows)


def similar_recommendations(
    model: AlternatingLeastSquares,
    item_ids: np.ndarray,
    seed_tracks: list[int],
    count: int,
) -> pd.DataFrame:
    item_index = {value: index for index, value in enumerate(item_ids)}
    rows: list[dict] = []
    for track_id in seed_tracks:
        if track_id not in item_index:
            continue
        positions, scores = model.similar_items(item_index[track_id], N=count + 1)
        rank = 0
        for position, score in zip(positions, scores):
            similar_track_id = int(item_ids[position])
            if similar_track_id == int(track_id):
                continue
            rank += 1
            rows.append(
                {
                    "track_id": int(track_id),
                    "similar_track_id": similar_track_id,
                    "score": float(score),
                    "rank": rank,
                }
            )
            if rank == count:
                break
    return pd.DataFrame(rows)


def build_candidates(
    personal: pd.DataFrame,
    popular: pd.DataFrame,
    users: pd.DataFrame,
    test_events: pd.DataFrame,
    personal_count: int,
    popular_count: int,
) -> pd.DataFrame:
    """Join ALS and global-popular candidates, add train-only features and test labels."""
    personal_candidates = personal.loc[personal["rank"] <= personal_count].copy()
    personal_candidates = personal_candidates.rename(columns={"score": "als_score"})
    personal_candidates = personal_candidates[["user_id", "track_id", "als_score"]]

    popular_candidates = popular.head(popular_count)[["track_id"]].copy()
    popular_candidates["join_key"] = 1
    user_frame = users[["user_id"]].copy()
    user_frame["join_key"] = 1
    popular_candidates = user_frame.merge(popular_candidates, on="join_key").drop(columns="join_key")
    popular_candidates["als_score"] = 0.0

    candidates = pd.concat([personal_candidates, popular_candidates], ignore_index=True)
    candidates = (
        candidates.sort_values("als_score", ascending=False)
        .drop_duplicates(["user_id", "track_id"])
        .reset_index(drop=True)
    )
    popularity = popular.set_index("track_id")["popularity"]
    history_size = users.set_index("user_id")["train_events"]
    candidates["log_popularity"] = np.log1p(
        candidates["track_id"].map(popularity).fillna(0).astype(float)
    )
    candidates["log_history_size"] = np.log1p(
        candidates["user_id"].map(history_size).fillna(0).astype(float)
    )

    relevant_pairs = test_events[["user_id", "track_id"]].drop_duplicates().copy()
    relevant_pairs["label"] = 1
    candidates = candidates.merge(relevant_pairs, on=["user_id", "track_id"], how="left")
    candidates["label"] = candidates["label"].fillna(0).astype(np.int8)
    return candidates


def rank_candidates(
    candidates: pd.DataFrame,
    train_users: set[int],
) -> tuple[CatBoostClassifier, pd.DataFrame]:
    train_mask = candidates["user_id"].isin(train_users)
    if candidates.loc[train_mask, "label"].nunique() < 2:
        raise RuntimeError("Ranking labels contain only one class")
    model = CatBoostClassifier(
        iterations=100,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        verbose=False,
        random_seed=RANDOM_STATE,
        allow_writing_files=False,
    )
    model.fit(candidates.loc[train_mask, FEATURES], candidates.loc[train_mask, "label"])
    ranked = candidates.copy()
    ranked["rank_score"] = model.predict_proba(ranked[FEATURES])[:, 1]
    ranked = ranked.sort_values(
        ["user_id", "rank_score", "track_id"], ascending=[True, False, True]
    )
    ranked["rank"] = ranked.groupby("user_id").cumcount().add(1)
    return model, ranked


def metric_at_k(
    recommendations: pd.DataFrame,
    evaluation_users: list[int],
    truth: dict[int, set[int]],
    popularity: pd.Series,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate every user; users without test events receive recall zero."""
    recommendation_groups = {
        int(user_id): group.nsmallest(k, "rank")["track_id"].astype(int).tolist()
        for user_id, group in recommendations.groupby("user_id")
    }
    precisions: list[float] = []
    recalls: list[float] = []
    unique_items: set[int] = set()
    novelties: list[float] = []
    total_interactions = float(popularity.sum())
    for user_id in evaluation_users:
        predicted = recommendation_groups.get(int(user_id), [])[:k]
        relevant = truth.get(int(user_id), set())
        hit_count = len(set(predicted) & relevant)
        precisions.append(hit_count / k)
        recalls.append(hit_count / len(relevant) if relevant else 0.0)
        unique_items.update(predicted)
        novelties.extend(
            -np.log2(max(float(popularity.get(track_id, 1)) / total_interactions, 1e-12))
            for track_id in predicted
        )
    return {
        "recall": float(np.mean(recalls)),
        "precision": float(np.mean(precisions)),
        "coverage": float(len(unique_items) / len(popularity)),
        "novelty": float(np.mean(novelties)),
        "user_coverage": float(len(recommendation_groups) / len(evaluation_users)),
    }


def repeated_popular(popular: pd.DataFrame, user_ids: list[int], k: int) -> pd.DataFrame:
    base = popular.head(k)[["track_id"]].copy()
    base["rank"] = np.arange(1, len(base) + 1)
    users = pd.DataFrame({"user_id": user_ids, "join_key": 1})
    base["join_key"] = 1
    return users.merge(base, on="join_key").drop(columns="join_key")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def upload_to_s3(
    bucket: str,
    endpoint_url: str,
    files: dict[Path, str],
) -> None:
    client = boto3.client("s3", endpoint_url=endpoint_url)
    for local_path, key in files.items():
        client.upload_file(str(local_path), bucket, key)
        log(f"Uploaded {local_path} to s3://{bucket}/{key}")


def run(args: argparse.Namespace) -> None:
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    con = connect()

    log("1/8 Preparing items.parquet and events.parquet")
    items_path, events_path = prepare_data(con, args.data_dir)

    log("2/8 Calculating EDA from source data")
    eda = calculate_eda(con, args.data_dir, items_path, events_path)
    eda_path = args.artifact_dir / "eda.json"
    write_json(eda_path, eda)

    log("3/8 Selecting users from train only and loading their events")
    users, train_counts, test_events = select_users_and_events(
        con,
        events_path,
        sample_users=args.sample_users,
        min_train_events=args.min_train_events,
    )

    log("4/8 Calculating global popularity from every train event")
    popularity = global_popularity(con, events_path)
    top_popular = popularity.head(args.popular_output_count).copy()
    top_popular["rank"] = np.arange(1, len(top_popular) + 1)
    top_popular_path = args.artifact_dir / "top_popular.parquet"
    top_popular.to_parquet(top_popular_path, index=False)

    log("5/8 Training ALS and producing personal/similar recommendations")
    als, user_item, user_ids, item_ids = fit_als(train_counts)
    personal = personal_recommendations(
        als, user_item, user_ids, item_ids, args.personal_count
    )
    personal_path = args.artifact_dir / "personal_als.parquet"
    personal.to_parquet(personal_path, index=False)
    seed_tracks = top_popular.head(args.similar_seed_count)["track_id"].astype(int).tolist()
    similar = similar_recommendations(
        als, item_ids, seed_tracks, args.similar_count
    )
    similar_path = args.artifact_dir / "similar.parquet"
    similar.to_parquet(similar_path, index=False)

    log("6/8 Building candidates, labels and ranker features")
    candidates = build_candidates(
        personal,
        popularity,
        users,
        test_events,
        personal_count=args.personal_candidate_count,
        popular_count=args.popular_candidate_count,
    )
    ranking_train_users, ranking_test_users = train_test_split(
        user_ids,
        train_size=0.7,
        random_state=RANDOM_STATE,
    )
    _, ranked = rank_candidates(candidates, set(map(int, ranking_train_users)))
    evaluation_users = list(map(int, ranking_test_users))
    recommendations = ranked.loc[
        ranked["user_id"].isin(evaluation_users) & ranked["rank"].le(args.personal_count)
    ].copy()
    recommendations_path = args.artifact_dir / "recommendations.parquet"
    recommendations.to_parquet(recommendations_path, index=False)

    log("7/8 Calculating offline metrics")
    truth = {
        int(user_id): set(group["track_id"].astype(int))
        for user_id, group in test_events.groupby("user_id")
    }
    popularity_series = popularity.set_index("track_id")["popularity"]
    popular_for_metrics = repeated_popular(popularity, evaluation_users, args.metric_k)
    personal_for_metrics = personal.loc[personal["user_id"].isin(evaluation_users)].copy()
    ranked_for_metrics = recommendations.copy()
    metrics = {
        "top_popular": metric_at_k(
            popular_for_metrics, evaluation_users, truth, popularity_series, args.metric_k
        ),
        "personal_als": metric_at_k(
            personal_for_metrics, evaluation_users, truth, popularity_series, args.metric_k
        ),
        "ranked": metric_at_k(
            ranked_for_metrics, evaluation_users, truth, popularity_series, args.metric_k
        ),
    }
    split_summary = con.execute(
        f"""
        SELECT
            CASE WHEN started_at < TIMESTAMP '{CUTOFF}' THEN 'train' ELSE 'test' END AS split,
            count(*) AS events,
            min(started_at) AS min_started_at,
            max(started_at) AS max_started_at
        FROM read_parquet('{events_path}')
        GROUP BY split
        ORDER BY split
        """
    ).fetchdf()
    results = {
        "cutoff": CUTOFF,
        "active_user_rule": (
            f"at least {args.min_train_events} interaction rows before cutoff; "
            f"deterministic hash sample of {args.sample_users} users"
        ),
        "selected_users": int(len(users)),
        "training_events": int(train_counts["weight"].sum()),
        "test_events": int(len(test_events)),
        "als_users": int(len(user_ids)),
        "als_items": int(len(item_ids)),
        "ranking_train_users": int(len(ranking_train_users)),
        "ranking_test_users": int(len(ranking_test_users)),
        "users_without_test_events": int(
            len(set(evaluation_users) - set(test_events["user_id"].astype(int)))
        ),
        "candidate_rule": {
            "personal_als_per_user": args.personal_candidate_count,
            "global_popular_per_user": args.popular_candidate_count,
            "als_score_for_popular_only_candidate": 0.0,
            "label": f"track appears in events at or after {CUTOFF}",
        },
        "coverage_denominator": "all unique tracks with at least one train interaction",
        "novelty_popularity_source": "interaction counts over all train events",
        "full_split": split_summary.astype(str).to_dict(orient="records"),
        "metrics_at_k": metrics,
    }
    results_path = args.artifact_dir / "results.json"
    write_json(results_path, results)

    log("8/8 Saving local artifacts and optionally uploading them to S3")
    if args.bucket:
        upload_to_s3(
            args.bucket,
            args.endpoint_url,
            {
                items_path: "recsys/data/items.parquet",
                events_path: "recsys/data/events.parquet",
                top_popular_path: "recsys/recommendations/top_popular.parquet",
                personal_path: "recsys/recommendations/personal_als.parquet",
                similar_path: "recsys/recommendations/similar.parquet",
                recommendations_path: "recsys/recommendations/recommendations.parquet",
                eda_path: "recsys/reports/eda.json",
                results_path: "recsys/reports/results.json",
            },
        )
    log(json.dumps(results, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--sample-users", type=int, default=5000)
    parser.add_argument("--min-train-events", type=int, default=20)
    parser.add_argument("--personal-count", type=int, default=100)
    parser.add_argument("--personal-candidate-count", type=int, default=100)
    parser.add_argument("--popular-candidate-count", type=int, default=100)
    parser.add_argument("--popular-output-count", type=int, default=1000)
    parser.add_argument("--similar-seed-count", type=int, default=500)
    parser.add_argument("--similar-count", type=int, default=20)
    parser.add_argument("--metric-k", type=int, default=10)
    parser.add_argument("--bucket", default=os.getenv("S3_BUCKET"))
    parser.add_argument(
        "--endpoint-url",
        default=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
