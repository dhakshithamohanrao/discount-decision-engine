"""The API.

    uv run uvicorn engine.api.main:app

A plan is a proposal. It can be exported only after a named person has approved it.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse

from engine import __version__
from engine.api.schemas import Approval, PlanInput, PlanOutput
from engine.paths import ROOT
from engine.service import NotApprovedError, PlanStore, Shop


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "shop"):  # tests bring their own small shop
        app.state.shop = Shop()
        app.state.store = PlanStore(os.environ.get("ENGINE_DB", ROOT / "plans.db"))
    yield


app = FastAPI(
    title="Discount decision engine",
    version=__version__,
    description="Voucher plans for a simulated shop. No real customers are in here.",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model_version": request.app.state.shop.model_version}


@app.post("/plans", status_code=201)
def create_plan(body: PlanInput, request: Request) -> PlanOutput:
    """Find the best plan for these rules and save it. Nothing is sent to anybody."""
    shop: Shop = request.app.state.shop
    store: PlanStore = request.app.state.store
    wanted = body.to_request()
    try:
        plan = shop.plan(wanted)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return PlanOutput(**store.get(store.save(shop, wanted, plan)))


@app.get("/plans/{plan_id}")
def read_plan(plan_id: str, request: Request) -> PlanOutput:
    try:
        return PlanOutput(**request.app.state.store.get(plan_id))
    except KeyError as error:
        raise HTTPException(404, "there is no such plan") from error


@app.post("/plans/{plan_id}/approve")
def approve_plan(plan_id: str, body: Approval, request: Request) -> PlanOutput:
    """Record that a person takes responsibility for this plan."""
    try:
        return PlanOutput(**request.app.state.store.approve(plan_id, body.approver))
    except KeyError as error:
        raise HTTPException(404, "there is no such plan") from error


@app.get("/plans/{plan_id}/export", response_class=PlainTextResponse)
def export_plan(plan_id: str, request: Request) -> PlainTextResponse:
    """The customer list as CSV. Refused until the plan is approved."""
    try:
        text = request.app.state.store.export(plan_id, request.app.state.shop.levels_eur)
    except KeyError as error:
        raise HTTPException(404, "there is no such plan") from error
    except NotApprovedError as error:
        raise HTTPException(409, str(error)) from error
    name = {"Content-Disposition": f'attachment; filename="plan_{plan_id}.csv"'}
    return PlainTextResponse(text, media_type="text/csv", headers=name)
