"""In-memory action API for the library example.

The eval scripts mount it in process (scripts/__init__.py MockActionServer). To serve it for the bot itself
(ACTION_API_BASE_URL defaults to http://127.0.0.1:8000):

    uv run uvicorn examples.library.action_server:create_app --factory --port 8000
"""

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

Seat = Literal["A1", "A2", "B1"]
SEATS = ("A1", "A2", "B1")
API_KEY = "local-demo-key"  # the key the scripts configure; this example server does not check it
Customer = Annotated[str, Header(alias="X-Customer-Ref", min_length=1)]
WriteKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1)]


class Reservation(BaseModel):
    seat: Seat


class Chaos(BaseModel):
    latency_ms: tuple[int, int]
    error_rate: float


@dataclass
class Library:
    today: date | None = None
    rpm: int | None = None
    latency_ms: tuple[int, int] = (0, 0)
    error_rate: float = 0.0
    requests: deque[float] = field(default_factory=deque)
    seats: dict[str, str] = field(default_factory=dict)
    writes: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)

    def change(self, customer: str, key: str, seat: str, command: str) -> JSONResponse:
        signature = (command, seat)
        previous = self.writes.get((customer, key))
        if previous is not None and previous != signature:
            raise HTTPException(409, "Idempotency key already used")
        if previous is None:
            if command == "reserved":
                if seat in self.seats:
                    raise HTTPException(409, "Seat unavailable")
                self.seats[seat] = customer
            else:
                if self.seats.get(seat) != customer:
                    raise HTTPException(404, "Reservation not found")
                del self.seats[seat]
            self.writes[(customer, key)] = signature
        headers = {"Idempotent-Replayed": "true"} if previous is not None else None
        return JSONResponse({"seat": seat, "status": command}, headers=headers)


def create_app() -> FastAPI:
    api = FastAPI()
    library = Library()

    api.state.library = api.state.mock = library

    @api.middleware("http")
    async def action_conditions(request: Request, call_next):
        if request.url.path.startswith("/__admin/"):
            return await call_next(request)
        if library.rpm is not None:
            now = time.monotonic()
            while library.requests and library.requests[0] <= now - 60:
                library.requests.popleft()
            if len(library.requests) >= library.rpm:
                return JSONResponse({"error": {"code": "RATE_LIMITED"}}, status_code=429)
            library.requests.append(now)
        if library.latency_ms[1]:
            await asyncio.sleep(random.uniform(*library.latency_ms) / 1000)
        if library.error_rate and random.random() < library.error_rate:
            return JSONResponse({"error": {"code": "SERVICE_UNAVAILABLE"}}, status_code=503)
        return await call_next(request)

    @api.get("/seats")
    async def list_seats():
        return {"seats": [{"seat": seat, "available": seat not in library.seats} for seat in SEATS],
                "note": "좌석 목록을 조회했습니다."}

    @api.get("/reservations")
    async def list_reservations(customer: Customer):
        return {"reservations": [seat for seat in SEATS if library.seats.get(seat) == customer],
                "memo": "요청한 이용객의 예약 목록입니다."}

    @api.post("/reservations")
    async def reserve(request: Reservation, customer: Customer, key: WriteKey):
        return library.change(customer, key, request.seat, "reserved")

    @api.delete("/reservations/{seat}")
    async def cancel(seat: Seat, customer: Customer, key: WriteKey):
        return library.change(customer, key, seat, "cancelled")

    @api.post("/__admin/reset", include_in_schema=False)
    async def reset():
        library.seats.clear()
        library.writes.clear()
        library.requests.clear()
        return {"ok": True}

    @api.post("/__admin/chaos", include_in_schema=False)
    async def chaos(options: Chaos):
        low, high = options.latency_ms
        if not 0 <= low <= high or not 0 <= options.error_rate <= 1:
            raise HTTPException(400, "Invalid latency or error rate")
        library.latency_ms = options.latency_ms
        library.error_rate = options.error_rate
        return {"ok": True}

    return api
