from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

from app.schemas.jobs import Job

router = APIRouter()


@router.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: UUID, request: Request) -> Job:
    try:
        return request.app.state.service.get(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "This analysis could not be found.") from exc
