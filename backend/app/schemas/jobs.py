from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelChoice = Literal["ensemble", "v4"]


class Timestamp(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    shot_number: int = Field(ge=1)
    start_time: float
    end_time: float

    @model_validator(mode="after")
    def ordered(self):
        if self.end_time <= self.start_time:
            raise ValueError("Shot end must follow shot start.")
        return self


class Prediction(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=100)


class Shot(BaseModel):
    shot_id: int
    start_time: float
    end_time: float
    clip_url: str
    top_predictions: list[Prediction]


class Accepted(BaseModel):
    job_id: UUID


class Job(Accepted):
    status: Literal["uploading", "detecting_shots", "clipping", "predicting", "completed", "failed"] = "uploading"
    model: ModelChoice = "ensemble"
    progress: int = Field(default=0, ge=0, le=100)
    frames: list[int] = Field(default_factory=list)
    results: list[Shot] = Field(default_factory=list)
    note: str | None = None
    error: str | None = None
