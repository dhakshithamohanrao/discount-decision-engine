import csv
import io

import pytest
from fastapi.testclient import TestClient

from engine.api.main import app
from engine.service import PlanStore, Shop


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app.state.shop = Shop(customers=10_000, experiment=80_000)
    app.state.store = PlanStore(tmp_path_factory.mktemp("db") / "plans.db")
    with TestClient(app) as test_client:
        yield test_client


def _create(client, **changes):
    response = client.post("/plans", json={"budget_eur": 2_000} | changes)
    assert response.status_code == 201, response.text
    return response.json()


def test_a_plan_stays_within_budget_and_names_its_model_and_data(client):
    plan = _create(client)
    assert 0 < plan["expected_cost_eur"] <= 2_000
    profit = plan["expected_profit_eur"]
    assert profit["low"] < profit["value"] < profit["high"]
    assert plan["model_version"] == client.get("/health").json()["model_version"]
    assert "Simulated" in plan["data_layer"]
    assert plan["control_group"] == 1_000
    names = {a["name"] for a in plan["alternatives"]}
    assert names == {"random", "everyone", "likely buyers", "no voucher"}


def test_export_is_refused_until_a_person_approves(client):
    plan = _create(client)
    url = f"/plans/{plan['id']}"
    refused = client.get(f"{url}/export")
    assert refused.status_code == 409 and "approve" in refused.json()["detail"]
    assert client.post(f"{url}/approve", json={"approver": "  "}).status_code == 422
    assert client.get(f"{url}/export").status_code == 409
    approved = client.post(f"{url}/approve", json={"approver": "Kim Example"}).json()
    assert approved["status"] == "approved" and approved["approved_by"] == "Kim Example"
    second = client.post(f"{url}/approve", json={"approver": "Somebody Else"}).json()
    assert second["approved_by"] == "Kim Example"  # the first approval stands
    export = client.get(f"{url}/export")
    assert export.status_code == 200
    rows = list(csv.DictReader(io.StringIO(export.text)))
    vouchers = [r for r in rows if r["group"] == "voucher"]
    assert len(vouchers) == plan["contacts"]
    assert sum(r["group"] == "control" for r in rows) == plan["control_group"]
    assert {r["voucher_eur"] for r in vouchers} <= {"5", "10", "15"}


def test_the_same_input_gives_the_same_plan(client):
    a, b = _create(client), _create(client)
    assert a["id"] != b["id"]
    for key in ("contacts", "vouchers", "expected_cost_eur", "expected_profit_eur"):
        assert a[key] == b[key]


def test_the_profit_trained_model_makes_its_own_plan(client):
    two_step = _create(client)
    trained = _create(client, approach="profit_trained")
    assert trained["rules"]["approach"] == "profit_trained"
    assert trained["expected_cost_eur"] <= trained["rules"]["budget_eur"]
    assert trained["vouchers"] != two_step["vouchers"]


def test_rules_are_applied(client):
    only = _create(client, vouchers_eur=[5])["vouchers"]
    assert only["10"] == only["15"] == 0 < only["5"]
    assert _create(client, max_contacts=50)["contacts"] <= 50
    everyone = list(range(10_000))
    nobody = _create(client, excluded_customers=everyone)
    assert nobody["contacts"] == 0 and nobody["recommended"] is False
    empty = _create(client, budget_eur=0)
    assert empty["contacts"] == 0 and empty["expected_profit_eur"]["value"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"budget_eur": -1},
        {"budget_eur": "lots"},
        {"vouchers_eur": [7]},
        {"vouchers_eur": []},
        {"control_share": 0},
        {"excluded_customers": [10_000]},
        {"surprise": 1},
        {"approach": "guess"},
    ],
)
def test_invalid_input_is_refused_with_a_reason(client, bad):
    response = client.post("/plans", json={"budget_eur": 100} | bad)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_an_unknown_plan_is_not_found(client):
    assert client.get("/plans/nope").status_code == 404
    assert client.get("/plans/nope/export").status_code == 404
    assert client.post("/plans/nope/approve", json={"approver": "Kim"}).status_code == 404
