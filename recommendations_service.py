"""FastAPI service that combines offline and online music recommendations."""

import os
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel


ARTIFACT_NAMES = ("top_popular.parquet", "personal_als.parquet", "similar.parquet")


class ListenEvent(BaseModel):
    user_id: int
    track_id: int


class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: list[int]
    source: str
    online_count: int
    offline_count: int


class RecommendationStore:
    def __init__(self) -> None:
        self.personal: dict[int, list[int]] = {}
        self.similar: dict[int, list[int]] = {}
        self.popular: list[int] = []
        self.history: dict[int, list[int]] = defaultdict(list)

    def _ensure_artifacts(self) -> Path:
        artifact_dir = Path(os.getenv("RECSYS_ARTIFACT_DIR", "artifacts"))
        artifact_dir.mkdir(parents=True, exist_ok=True)
        missing = [name for name in ARTIFACT_NAMES if not (artifact_dir / name).exists()]
        if not missing:
            return artifact_dir
        bucket = os.getenv("S3_BUCKET")
        if not bucket:
            raise RuntimeError("Set RECSYS_ARTIFACT_DIR or S3_BUCKET with S3 credentials.")
        client = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"))
        for name in missing:
            client.download_file(bucket, f"recsys/recommendations/{name}", artifact_dir / name)
        return artifact_dir

    def load(self) -> None:
        artifact_dir = self._ensure_artifacts()
        popular = pd.read_parquet(artifact_dir / "top_popular.parquet").sort_values("rank")
        personal = pd.read_parquet(artifact_dir / "personal_als.parquet").sort_values(["user_id", "rank"])
        similar = pd.read_parquet(artifact_dir / "similar.parquet").sort_values(["track_id", "rank"])
        self.popular = popular["track_id"].astype(int).tolist()
        self.personal = {int(user): group["track_id"].astype(int).tolist() for user, group in personal.groupby("user_id")}
        self.similar = {int(track): group["similar_track_id"].astype(int).tolist() for track, group in similar.groupby("track_id")}

    @staticmethod
    def _unique(values: list[int]) -> list[int]:
        return list(dict.fromkeys(values))

    def add_history(self, user_id: int, track_id: int) -> None:
        self.history[user_id] = (self.history[user_id] + [track_id])[-20:]

    def online_candidates(self, user_id: int) -> list[int]:
        listened = set(self.history.get(user_id, []))
        values: list[int] = []
        for track_id in reversed(self.history.get(user_id, [])):
            values.extend(self.similar.get(track_id, []))
        return [track_id for track_id in self._unique(values) if track_id not in listened]

    def recommend(self, user_id: int, limit: int) -> RecommendationResponse:
        listened = set(self.history.get(user_id, []))
        online = self.online_candidates(user_id)
        personal = self.personal.get(user_id, [])
        offline = personal if personal else self.popular
        offline = [track_id for track_id in offline if track_id not in listened]
        if online and personal:
            source = "mixed"
        elif online:
            source = "mixed_online_top_popular"
        elif personal:
            source = "personal"
        else:
            source = "top_popular"
        result: list[int] = []
        for index in range(max(len(online), len(offline))):
            if index < len(online):
                result.append(online[index])
            if index < len(offline):
                result.append(offline[index])
            result = self._unique(result)
            if len(result) >= limit:
                break
        final = result[:limit]
        online_set, offline_set = set(online), set(offline)
        return RecommendationResponse(
            user_id=user_id,
            recommendations=final,
            source=source,
            online_count=sum(track in online_set for track in final),
            offline_count=sum(track in offline_set for track in final),
        )


store = RecommendationStore()


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.load()
    yield


app = FastAPI(title="Music recommendations", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/events", status_code=201)
def add_event(event: ListenEvent) -> dict[str, int]:
    store.add_history(event.user_id, event.track_id)
    return event.model_dump()


@app.delete("/history/{user_id}")
def clear_history(user_id: int) -> dict[str, int]:
    store.history.pop(user_id, None)
    return {"user_id": user_id}


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def get_recommendations(user_id: int, limit: int = Query(default=10, ge=1, le=100)) -> RecommendationResponse:
    if not store.popular:
        raise HTTPException(status_code=503, detail="Recommendation artifacts are not loaded")
    return store.recommend(user_id, limit)
