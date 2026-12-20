"""Load scenario.json into a running API, run its searches and report what came back.

    uv run python -m manual_tests.run_scenario                  # add the data, then search
    uv run python -m manual_tests.run_scenario --search-only    # search again, add nothing

API keys are read from TENANT_API_KEYS in .env. Running without --search-only twice adds the
documents twice.
"""

import argparse
import json
import sys
from http import HTTPStatus
from pathlib import Path

import httpx

from app.config import get_settings
from app.constants import API_KEY_HEADER
from app.schemas.search import ResultType

SCENARIO_PATH = Path(__file__).with_name("scenario.json")
RESULTS_PATH = Path(__file__).with_name("results.json")
# Generous, because adding a document waits for embedding and a summary with thinking enabled.
DEFAULT_TIMEOUT_SECONDS = 180.0


def client_id_for(api: httpx.Client, email: str) -> str | None:
    response = api.get("/search", params={"q": email, "type": ResultType.CLIENT})
    response.raise_for_status()
    return next((r["client"]["id"] for r in response.json() if r["client"]["email"] == email), None)


def add_data(apis: dict[str, httpx.Client], clients: list[dict]) -> None:
    for entry in clients:
        api, body = apis[entry["tenant"]], entry["client"]
        response = api.post("/clients", json=body)
        if response.status_code == HTTPStatus.CONFLICT:
            client_id = client_id_for(api, body["email"])
            print(f"[{entry['tenant']}] {body['email']}: already exists")
        else:
            response.raise_for_status()
            client_id = response.json()["id"]
            print(f"[{entry['tenant']}] {body['email']}: created")
        for document in entry["documents"]:
            response = api.post(f"/clients/{client_id}/documents", json=document)
            response.raise_for_status()
            stored = response.json()
            print(
                f"    {document['title']}: {len(document['content']):,} chars, "
                f"{stored['indexing_status']}, "
                f"summary {'saved' if stored['summary'] else 'MISSING'}, "
                f"{response.elapsed.total_seconds():.1f}s"
            )


def describe(result: dict) -> str:
    who = result["client"]["email"]
    what = "client" if result["type"] == ResultType.CLIENT else result["document"]["title"]
    return f"{result['score']:.3f}  {what}  ({who})"


def is_document(result: dict, expected: dict) -> bool:
    return (
        result["type"] == ResultType.DOCUMENT
        and result["client"]["email"] == expected["client"]
        and result["document"]["title"] == expected["title"]
        and expected.get("snippet_contains", "") in result["snippet"]
    )


def meets(results: list[dict], expect: dict) -> bool:
    first = results[0] if results else None
    checks = {
        "empty": lambda _: not results,
        "clients": lambda emails: sorted(r["client"]["email"] for r in results) == sorted(emails),
        "top_client": lambda email: (
            bool(first) and first["type"] == ResultType.CLIENT and first["client"]["email"] == email
        ),
        "top_document": lambda wanted: bool(first) and is_document(first, wanted),
        "top_title": lambda title: bool(first) and first["document"]["title"] == title,
        "without_snippet": lambda text: all(text not in r.get("snippet", "") for r in results),
    }
    return all(checks[name](value) for name, value in expect.items())


def run_searches(
    apis: dict[str, httpx.Client], searches: list[dict], owners: dict[str, set[str]]
) -> list[dict]:
    outcomes = []
    for number, search in enumerate(searches, start=1):
        params = {key: search[key] for key in ("q", "type") if key in search}
        response = apis[search["tenant"]].get("/search", params=params)
        response.raise_for_status()
        results = response.json()
        # Checked on every search, whatever else it expects.
        leaked = [r for r in results if r["client"]["email"] not in owners[search["tenant"]]]
        passed = meets(results, search["expect"]) and not leaked
        outcomes.append(search | {"passed": passed, "leaked": len(leaked), "results": results})

        kind = f" type={search['type']}" if "type" in search else ""
        print(f"\n{number}. {'PASS' if passed else 'FAIL'}  {search['check']}")
        print(f"   {search['tenant']}  q={search['q']!r}{kind}")
        for result in results:
            print(f"     {describe(result)}")
        if not results:
            print("     (no results)")
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()

    scenario = json.loads(SCENARIO_PATH.read_text())
    keys = {
        tenant: key.get_secret_value() for key, tenant in get_settings().tenant_api_keys.items()
    }
    apis = {
        tenant: httpx.Client(
            base_url=args.base_url, timeout=args.timeout, headers={API_KEY_HEADER: key}
        )
        for tenant, key in keys.items()
    }
    owners: dict[str, set[str]] = {tenant: set() for tenant in keys}
    for entry in scenario["clients"]:
        owners[entry["tenant"]].add(entry["client"]["email"])

    if not args.search_only:
        add_data(apis, scenario["clients"])
    outcomes = run_searches(apis, scenario["searches"], owners)
    for api in apis.values():
        api.close()

    RESULTS_PATH.write_text(json.dumps(outcomes, indent=2, ensure_ascii=False) + "\n")
    passed = sum(outcome["passed"] for outcome in outcomes)
    leaked = sum(outcome["leaked"] for outcome in outcomes)
    print(f"\n{passed}/{len(outcomes)} checks passed, {leaked} cross-tenant results")
    sys.exit(passed != len(outcomes))


if __name__ == "__main__":
    main()
