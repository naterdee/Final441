#!/usr/bin/env python3
"""
Flight price collector with two independent sources, so you can cross-check data.

  apify        Apify actor kuezi/flight-offers-api (Google Flights data, paid per search)
  fastflights  the `fast-flights` Python library (scrapes Google Flights, free, can be blocked)

COMMANDS
  python collect_fares.py probe      one test search per source; prints what came back (no files written)
  python collect_fares.py collect    daily collection (default command)
  python collect_fares.py validate   quality report on the data collected so far

OPTIONS (probe and collect)
  --sources apify,fastflights   which sources to use (default: both)

SETUP (a fresh virtual environment avoids package version conflicts)
  python3 -m venv .venv && source .venv/bin/activate
  pip install requests fast-flights
  export APIFY_TOKEN="your_token"     # Apify Console -> Settings -> API & Integrations

SCHEDULE (once a day)
  cron:   0 9 * * * cd /path/to/project && /usr/bin/python3 collect_fares.py collect >> collect.log 2>&1
  Windows: Task Scheduler -> Daily -> python collect_fares.py collect

FILES
  fare_prices.csv        one row per (query_date, source, route, departure_date, airline)
  tracked_flights.json   fixed departure dates being tracked (created on first run)
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

# ----------------------------------------------------------------------------
# CONFIG: edit this section
# ----------------------------------------------------------------------------

ROUTES = [
    ("LAX", "ORD"),
    ("ORD", "LAX"),
    ("JFK", "LAX"),
    ("ATL", "DFW"),
    ("DEN", "SEA"),
    ("SFO", "JFK"),
    ("ORD", "MIA"),
    ("BOS", "DCA"),
    ("DFW", "LAS"),
    ("PHX", "ORD"),
]

# Days after FIRST RUN to use as departure dates (spread across 15-75 days).
# API calls per day per source = len(ROUTES) * len(DEPARTURE_OFFSETS_DAYS).
DEPARTURE_OFFSETS_DAYS = [25, 40, 55, 70]

# Keep only these airline codes, or None to keep everything (recommended: filter
# later, after you see which airlines actually show up in `probe`).
AIRLINES = None  # e.g. {"UA", "AA", "DL", "WN"}

CURRENCY = "USD"
ADULTS = 1

# Apify: you pay $0.003 per search + $0.0005 per offer saved, so a search with
# 15 offers costs about $0.0105. 40 searches/day is roughly $0.42/day.
APIFY_MAX_OFFERS = 15
# Limit paid Apify searches to these routes (fast-flights, which is free, still
# covers every route in ROUTES). 12 searches/day is about $0.13/day, which fits
# a $5/month credit. Set to None to query all routes with Apify.
APIFY_ONLY_ROUTES = {"LAX-ORD", "ATL-DFW", "JFK-LAX"}
APIFY_ACTOR = "kuezi~flight-offers-api"
SECONDS_BETWEEN_APIFY_CALLS = 1.0

# fast-flights (v3 API): keep delays generous to avoid being blocked. If Google
# starts blocking you anyway, fast-flights supports proxies; see its docs.
FASTFLIGHTS_DELAY_RANGE = (3.0, 6.0)  # random seconds between calls

MAX_RETRIES = 3

PRICES_CSV = Path("fare_prices.csv")
STATE_FILE = Path("tracked_flights.json")

CSV_FIELDS = [
    "query_date",
    "query_timestamp",
    "source",
    "origin",
    "destination",
    "route",
    "departure_date",
    "days_until_departure",
    "airline",
    "price",
    "currency",
    "num_stops",
    "outbound_departure_time",
]

AIRLINE_NAME_TO_CODE = {
    "united": "UA",
    "american": "AA",
    "delta": "DL",
    "southwest": "WN",
    "alaska": "AS",
    "jetblue": "B6",
    "spirit": "NK",
    "frontier": "F9",
    "hawaiian": "HA",
    "sun country": "SY",
}

# ----------------------------------------------------------------------------
# Sources. Each has .name and .search(origin, dest, dep_date) -> list of offers
# where an offer is {"airline", "price", "stops", "dep_time"}.
# ----------------------------------------------------------------------------


class ApifySource:
    name = "apify"

    def __init__(self, token):
        self.token = token
        self.session = requests.Session()
        self.last_raw = []  # first raw item of the last search (for probe)

    def search(self, origin, dest, dep_date):
        url = f"https://api.apify.com/v2/acts/{APIFY_ACTOR}/run-sync-get-dataset-items"
        body = {
            "endpoint": "flight-offers",
            "originLocationCode": origin,
            "destinationLocationCode": dest,
            "departureDate": dep_date,
            "adults": ADULTS,
            "travelClass": "ECONOMY",
            "currencyCode": CURRENCY,
            "max": APIFY_MAX_OFFERS,
            "country": "us",
            "language": "en",
        }
        headers = {"Authorization": f"Bearer {self.token}"}

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.post(url, json=body, headers=headers, timeout=320)
            except requests.RequestException as exc:
                logging.warning("[apify] network error (attempt %d): %s", attempt, exc)
                time.sleep(2 ** attempt)
                continue

            if resp.status_code in (200, 201):
                items = resp.json()
                if not isinstance(items, list):
                    items = [items]
                self.last_raw = items[:1]
                offers = []
                for item in items:
                    if item.get("type", "flight-offer") != "flight-offer":
                        continue
                    parsed = parse_apify_offer(item)
                    if parsed:
                        offers.append(parsed)
                return offers
            if resp.status_code == 429 or resp.status_code >= 500:
                logging.warning("[apify] HTTP %d, retrying", resp.status_code)
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Apify HTTP {resp.status_code}: {resp.text[:300]}")

        raise RuntimeError("Apify: gave up after retries")


def parse_apify_offer(offer):
    try:
        price = float(offer["price"].get("grandTotal") or offer["price"]["total"])
        segments = offer["itineraries"][0]["segments"]
        carriers = offer.get("validatingAirlineCodes") or [segments[0]["carrierCode"]]
        return {
            "airline": carriers[0],
            "price": price,
            "stops": len(segments) - 1,
            "dep_time": segments[0]["departure"]["at"],
        }
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


class FastFlightsSource:
    name = "fastflights"

    def __init__(self):
        # Uses the fast-flights v3 API (create_query + get_flights).
        try:
            from fast_flights import FlightQuery, Passengers, create_query, get_flights
        except ImportError as exc:
            raise RuntimeError(
                f"fast-flights import failed ({exc}). "
                "Run: pip install --upgrade fast-flights"
            )
        self._FlightQuery = FlightQuery
        self._Passengers = Passengers
        self._create_query = create_query
        self._get_flights = get_flights
        self.last_raw = []

    def search(self, origin, dest, dep_date):
        last_exc = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                query = self._create_query(
                    flights=[
                        self._FlightQuery(
                            date=dep_date, from_airport=origin, to_airport=dest
                        )
                    ],
                    trip="one-way",
                    seat="economy",
                    passengers=self._Passengers(adults=ADULTS),
                    language="en-US",
                    currency=CURRENCY,
                )
                results = list(self._get_flights(query) or [])
                self.last_raw = [repr(r) for r in results[:1]]
                return [o for o in map(parse_fastflights_offer, results) if o]
            except Exception as exc:  # library raises assorted exception types
                last_exc = exc
                logging.warning("[fastflights] error (attempt %d): %s", attempt, exc)
                time.sleep(5 * attempt)
        raise RuntimeError(f"fast-flights failed after retries: {last_exc}")


def parse_fastflights_offer(result):
    """result = one itinerary: has .price, .airlines (names) and .flights (legs)."""
    price_raw = getattr(result, "price", None)
    if not price_raw:
        return None
    digits = re.sub(r"[^\d.]", "", str(price_raw))
    if not digits:
        return None
    try:
        price = float(digits)
    except ValueError:
        return None
    if price <= 0:
        return None

    airlines = getattr(result, "airlines", None) or []
    if isinstance(airlines, str):
        airlines = [airlines]
    name = str(airlines[0]).strip() if airlines else ""
    airline = name or "UNKNOWN"
    for key, code in AIRLINE_NAME_TO_CODE.items():
        if key in name.lower():
            airline = code
            break

    legs = getattr(result, "flights", None) or []
    return {
        "airline": airline,
        "price": price,
        "stops": max(len(legs) - 1, 0) if legs else "",
        "dep_time": format_ff_datetime(getattr(legs[0], "departure", None)) if legs else "",
    }


def format_ff_datetime(dt):
    """SimpleDatetime(date=(y, m, d), time=(h, m)) -> 'YYYY-MM-DDTHH:MM:00'."""
    try:
        y, mo, d = dt.date
        t = tuple(dt.time) + (0, 0)
        return f"{y:04d}-{mo:02d}-{d:02d}T{t[0]:02d}:{t[1]:02d}:00"
    except Exception:
        return str(dt) if dt is not None else ""


def build_sources(names):
    sources = []
    for name in names:
        name = name.strip().lower()
        try:
            if name == "apify":
                token = os.environ.get("APIFY_TOKEN")
                if not token:
                    logging.error("APIFY_TOKEN is not set; skipping apify source")
                    continue
                sources.append(ApifySource(token))
            elif name == "fastflights":
                sources.append(FastFlightsSource())
            else:
                logging.error("Unknown source %r (use apify, fastflights)", name)
        except RuntimeError as exc:
            logging.error("Could not start source %s: %s", name, exc)
    if not sources:
        sys.exit("No usable sources. Fix the errors above.")
    return sources


def cheapest_per_airline(offers):
    best = {}
    for o in offers:
        if AIRLINES is not None and o["airline"] not in AIRLINES:
            continue
        cur = best.get(o["airline"])
        if cur is None or o["price"] < cur["price"]:
            best[o["airline"]] = o
    return best


def pause(source):
    if source.name == "fastflights":
        time.sleep(random.uniform(*FASTFLIGHTS_DELAY_RANGE))
    else:
        time.sleep(SECONDS_BETWEEN_APIFY_CALLS)


# ----------------------------------------------------------------------------
# Tracked flights and CSV
# ----------------------------------------------------------------------------


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"flights": []}


def update_state(state, today):
    have = {(f["origin"], f["destination"]) for f in state["flights"]}
    for origin, dest in ROUTES:
        if (origin, dest) in have:
            continue
        for offset in DEPARTURE_OFFSETS_DAYS:
            state["flights"].append(
                {
                    "origin": origin,
                    "destination": dest,
                    "departure_date": (today + timedelta(days=offset)).isoformat(),
                }
            )
        logging.info("Now tracking %s-%s", origin, dest)
    STATE_FILE.write_text(json.dumps(state, indent=2))
    return state


def already_logged_today(today_str):
    done = set()
    if not PRICES_CSV.exists():
        return done
    with PRICES_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["query_date"] == today_str:
                done.add(
                    (row["source"], row["origin"], row["destination"], row["departure_date"])
                )
    return done


def append_rows(rows):
    new_file = not PRICES_CSV.exists()
    with PRICES_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------


def cmd_probe(source_names):
    """One search per source, printed in full. Writes nothing."""
    sources = build_sources(source_names)
    origin, dest = ROUTES[0]
    dep = (date.today() + timedelta(days=30)).isoformat()
    print(f"Probing {origin}-{dest} departing {dep}\n")
    for src in sources:
        print(f"=== {src.name} ===")
        try:
            offers = src.search(origin, dest, dep)
        except Exception as exc:
            print(f"FAILED: {exc}\n")
            continue
        if not offers:
            print("Returned 0 usable offers.\n")
            continue
        airlines = sorted({o["airline"] for o in offers})
        cheapest = min(offers, key=lambda o: o["price"])
        print(f"offers parsed: {len(offers)}")
        print(f"airlines seen: {', '.join(airlines)}")
        print(f"cheapest: ${cheapest['price']:.2f} ({cheapest['airline']}, {cheapest['stops']} stops)")
        print("first raw item (check the fields look right):")
        print(json.dumps(src.last_raw, indent=2, default=str)[:1500], "\n")
        pause(src)


def cmd_collect(source_names):
    sources = build_sources(source_names)
    today = date.today()
    today_str = today.isoformat()
    state = update_state(load_state(), today)
    done = already_logged_today(today_str)

    targets = [
        f for f in state["flights"] if date.fromisoformat(f["departure_date"]) > today
    ]
    logging.info(
        "%d flights x %d sources (%d source-queries already done today)",
        len(targets), len(sources), len(done),
    )

    rows_by_source = defaultdict(int)
    fails_by_source = defaultdict(int)

    for f in targets:
        days_out = (date.fromisoformat(f["departure_date"]) - today).days
        for src in sources:
            key = (src.name, f["origin"], f["destination"], f["departure_date"])
            if key in done:
                continue
            if (
                src.name == "apify"
                and APIFY_ONLY_ROUTES is not None
                and f"{f['origin']}-{f['destination']}" not in APIFY_ONLY_ROUTES
            ):
                continue
            try:
                offers = src.search(f["origin"], f["destination"], f["departure_date"])
            except Exception as exc:
                fails_by_source[src.name] += 1
                logging.error(
                    "[%s] %s-%s %s failed: %s",
                    src.name, f["origin"], f["destination"], f["departure_date"], exc,
                )
                pause(src)
                continue

            best = cheapest_per_airline(offers)
            now = datetime.now().isoformat(timespec="seconds")
            rows = [
                {
                    "query_date": today_str,
                    "query_timestamp": now,
                    "source": src.name,
                    "origin": f["origin"],
                    "destination": f["destination"],
                    "route": f"{f['origin']}-{f['destination']}",
                    "departure_date": f["departure_date"],
                    "days_until_departure": days_out,
                    "airline": o["airline"],
                    "price": o["price"],
                    "currency": CURRENCY,
                    "num_stops": o["stops"],
                    "outbound_departure_time": o["dep_time"],
                }
                for o in best.values()
            ]
            if rows:
                append_rows(rows)
                rows_by_source[src.name] += len(rows)
            logging.info(
                "[%s] %s-%s %s: %d offers, %d rows",
                src.name, f["origin"], f["destination"], f["departure_date"],
                len(offers), len(rows),
            )
            pause(src)

    for src in sources:
        logging.info(
            "Done [%s]: %d rows written, %d failed searches",
            src.name, rows_by_source[src.name], fails_by_source[src.name],
        )
    logging.info("Run `python collect_fares.py validate` to check data quality.")


def load_rows():
    rows = []
    if not PRICES_CSV.exists():
        return rows
    with PRICES_CSV.open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                r["price"] = float(r["price"])
                r["days_until_departure"] = int(r["days_until_departure"])
            except ValueError:
                continue
            rows.append(r)
    return rows


def cmd_validate():
    rows = load_rows()
    if not rows:
        print(f"No data in {PRICES_CSV} yet. Run `collect` first.")
        return

    qdates = sorted({r["query_date"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    print(f"Rows: {len(rows)} | query days: {len(qdates)} ({qdates[0]} to {qdates[-1]})")
    print(f"Airlines seen: {', '.join(sorted({r['airline'] for r in rows}))}\n")

    # Market-minimum price per (source, route, departure_date, query_date)
    mins = {}
    for r in rows:
        k = (r["source"], r["route"], r["departure_date"], r["query_date"])
        mins[k] = min(mins.get(k, float("inf")), r["price"])

    for src in sources:
        print(f"--- {src} ---")
        n_rows = sum(1 for r in rows if r["source"] == src)
        series = defaultdict(dict)  # (route, dep) -> {query_date: min price}
        for (s, route, dep, qd), p in mins.items():
            if s == src:
                series[(route, dep)][qd] = p

        multi = [s for s in series.values() if len(s) >= 2]
        varying = [s for s in multi if len(set(s.values())) > 1]
        print(f"rows: {n_rows} | flights tracked: {len(series)}")
        print(f"flights with >=2 days of data: {len(multi)}")
        if multi:
            print(
                f"flights whose price ever changed: {len(varying)}/{len(multi)} "
                f"({100 * len(varying) / len(multi):.0f}%)  <- near 0% means static/fake data"
            )

        # Coverage: observed days vs. days between first and last observation
        cov = []
        for s in multi:
            ds = sorted(date.fromisoformat(d) for d in s)
            expected = (ds[-1] - ds[0]).days + 1
            cov.append(len(ds) / expected)
        if cov:
            print(f"median daily coverage: {100 * statistics.median(cov):.0f}%")

        # Day-over-day changes and jumps
        changes, jumps = [], []
        for (route, dep), s in series.items():
            ds = sorted(s)
            for a, b in zip(ds, ds[1:]):
                if (date.fromisoformat(b) - date.fromisoformat(a)).days != 1:
                    continue
                pct = (s[b] - s[a]) / s[a] * 100
                changes.append(abs(pct))
                if abs(pct) >= 50:
                    jumps.append((route, dep, a, b, s[a], s[b]))
        if changes:
            print(
                f"median |day-over-day change|: {statistics.median(changes):.1f}% | "
                f"jumps >=50%: {len(jumps)}"
            )
            for route, dep, a, b, pa, pb in jumps[:3]:
                print(f"   jump: {route} dep {dep}: ${pa:.0f} ({a}) -> ${pb:.0f} ({b})")

        bad = [r for r in rows if r["source"] == src and not (20 <= r["price"] <= 5000)]
        print(f"suspicious prices (<$20 or >$5000): {len(bad)}\n")

    if len(sources) >= 2:
        a, b = sources[0], sources[1]
        diffs = []
        for (s, route, dep, qd), p in mins.items():
            if s != a:
                continue
            other = mins.get((b, route, dep, qd))
            if other:
                diffs.append(((p - other) / other * 100, route, dep, qd, p, other))
        print(f"--- cross-check: {a} vs {b} (market-minimum price, same flight and day) ---")
        if not diffs:
            print("No overlapping observations yet.")
        else:
            absd = [abs(d[0]) for d in diffs]
            within = sum(1 for x in absd if x <= 10)
            print(f"comparable observations: {len(diffs)}")
            print(f"median |difference|: {statistics.median(absd):.1f}%")
            print(f"within 10% of each other: {100 * within / len(diffs):.0f}%")
            print(f"{a} vs {b} on average: {statistics.mean(d[0] for d in diffs):+.1f}%")
            worst = sorted(diffs, key=lambda d: -abs(d[0]))[:3]
            for pct, route, dep, qd, p, o in worst:
                print(f"   largest gap: {route} dep {dep} on {qd}: {a} ${p:.0f} vs {b} ${o:.0f} ({pct:+.0f}%)")
        print()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Flight price collector")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("collect", "probe"):
        p = sub.add_parser(name)
        p.add_argument("--sources", default="apify,fastflights")
    sub.add_parser("validate")
    args = parser.parse_args()

    cmd = args.cmd or "collect"
    sources = getattr(args, "sources", "apify,fastflights").split(",")

    if cmd == "probe":
        cmd_probe(sources)
    elif cmd == "validate":
        cmd_validate()
    else:
        cmd_collect(sources)


if __name__ == "__main__":
    main()
