import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread

from fastapi import FastAPI, Response

from .diagnosis.facade import DiagnosisFacade, is_window
from .messaging import repository
from .messaging.consumer import Worker

CASES = Path(os.getenv("DIAGNOSIS_CASES", "runs/prepared/cases"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = Worker(DiagnosisFacade(CASES))
    app.state.worker = worker
    thread = Thread(target=worker.run, name="kafka-consumer")
    thread.start()
    try:
        yield
    finally:
        worker.stop.set()
        await asyncio.to_thread(thread.join)


app = FastAPI(lifespan=lifespan, openapi_url=None)


@app.api_route("/health", methods=["GET", "HEAD"])
def health(response: Response) -> dict[str, bool]:
    ready = (
        app.state.worker.ready()
        and repository.ready()
        and any(is_window(path) for path in CASES.glob("*.json"))
    )
    if not ready:
        response.status_code = 503
    return {"ready": ready}
