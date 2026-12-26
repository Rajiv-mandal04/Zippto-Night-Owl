"""
Zippto Night Owl Dashboard

Run with:
    python night_owl.py

Dependencies:
    pandas
    numpy

Data is read automatically from:
    ../data/cleaned
    ../data/raw

Ask the Data works offline. No API key is needed.
"""

import os
import argparse
import json
import re
import socket
import sys
import webbrowser
import gc

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

HERE = Path(__file__).resolve().parent

LAUNCH = pd.Timestamp("2026-09-28")

HOURS = [
    "12-1AM",
    "1-2AM",
    "2-3AM",
    "3-4AM"
]


# --------------------------------------------------
# FILE HANDLING
# --------------------------------------------------

def find(name, root):
    """Find a file in the expected data directories."""

    for directory in (
        root / "data" / "cleaned",
        root / "data" / "raw",
        root / "data",
        root,
        HERE
    ):
        file_path = directory / name

        if file_path.exists():
            return file_path

    sys.exit(
        f"\nFile not found: {name}\n"
        f"Put it in {root / 'data' / 'cleaned'} "
        f"or {root / 'data' / 'raw'}."
    )


# --------------------------------------------------
# LOAD AND PREPARE DATA
# MEMORY-OPTIMIZED VERSION
# --------------------------------------------------

def load(root):

    global O, COST_ALL, ASSIGN, EMPTY_COST
    global END, DUPES, UTC_ROWS

    print("Loading data...")

    # --------------------------------------------------
    # 1. LOAD ONLY REQUIRED ORDER COLUMNS
    # --------------------------------------------------

    o = pd.read_csv(
        find("delivered_orders.csv", root),
        usecols=[
            "order_id",
            "customer_id",
            "store_id",
            "city",
            "created_at",
            "gmv",
            "discount",
            "delivery_fee",
            "delivered_minutes",
            "promised_minutes"
        ],
        dtype={
            "order_id": "string"
        }
    )

    # --------------------------------------------------
    # 2. LOAD REFUNDS
    # --------------------------------------------------

    ref = pd.read_csv(
        find("refunded_orders.csv", root),
        usecols=[
            "order_id",
            "gmv"
        ],
        dtype={
            "order_id": "string"
        }
    )

    # --------------------------------------------------
    # 3. LOAD COST CONFIGURATION
    # --------------------------------------------------

    sheet = json.loads(
        find("cost_sheet.json", root).read_text(
            encoding="utf-8"
        )
    )

    rider = (
        pd.read_csv(
            find("cost_rider_by_hour.csv", root)
        )
        .set_index("hour")["rider_cost_per_order"]
    )

    stores = pd.read_csv(
        find("stores.csv", root),
        usecols=[
            "store_id",
            "city",
            "night_enabled"
        ]
    )

    # --------------------------------------------------
    # 4. LOAD EXPERIMENT ASSIGNMENTS
    # --------------------------------------------------

    ASSIGN = pd.read_csv(
        find("experiment_assignment.csv", root),
        usecols=[
            "customer_id",
            "experiment_group"
        ]
    )

    # --------------------------------------------------
    # 5. OPTIONAL CLEANING SUMMARY
    # --------------------------------------------------

    try:

        DUPES = json.loads(
            find("cleaning_summary.json", root).read_text(
                encoding="utf-8"
            )
        )["duplicate_order_rows_removed"]

    except SystemExit:

        DUPES = None

    # --------------------------------------------------
    # 6. COUNT UTC TIMESTAMPS USING CHUNKS
    # --------------------------------------------------

    try:

        raw_file = find("orders.csv", root)

        UTC_ROWS = 0

        for chunk in pd.read_csv(
            raw_file,
            usecols=["created_at"],
            dtype={"created_at": "string"},
            chunksize=50000
        ):

            stamps = (
                chunk["created_at"]
                .astype(str)
                .str.strip()
            )

            UTC_ROWS += int(
                stamps.str.endswith(
                    ("Z", "+00:00")
                ).sum()
            )

            del chunk, stamps

        gc.collect()

    except SystemExit:

        UTC_ROWS = None

    # --------------------------------------------------
    # 7. CONVERT TIMESTAMPS TO IST
    # --------------------------------------------------

    t = (
        pd.to_datetime(
            o["created_at"],
            utc=True,
            format="ISO8601"
        )
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    o["date"] = t.dt.normalize()

    o["hour"] = t.dt.hour

    o["night"] = o["hour"] < 4

    o["since"] = t >= LAUNCH

    # Timestamp column is no longer required.
    del t

    o.drop(
        columns=["created_at"],
        inplace=True
    )

    gc.collect()

    # --------------------------------------------------
    # 8. LINK REFUNDS TO ORIGINAL ORDERS
    # --------------------------------------------------

    ref["order_id"] = (
        ref["order_id"]
        .str.replace(
            r"-R$",
            "",
            regex=True
        )
    )

    r = (
        ref.groupby(
            "order_id",
            sort=False
        )["gmv"]
        .sum()
        .abs()
    )

    o["refund"] = (
        o["order_id"]
        .map(r)
        .fillna(0.0)
    )

    del ref, r

    o.drop(
        columns=["order_id"],
        inplace=True
    )

    gc.collect()

    # --------------------------------------------------
    # 9. CALCULATE REVENUE
    # --------------------------------------------------

    o["revenue"] = (
        sheet["gross_margin_on_goods"]
        * (
            o.gmv
            - o.discount
            - o.refund
        )
        + o.delivery_fee
    )

    # --------------------------------------------------
    # 10. CALCULATE VARIABLE COST
    # --------------------------------------------------

    o["variable"] = (
        o.revenue
        - o.hour.map(rider)
        - sheet["packaging_cost_per_order"]
    )

    del rider

    # --------------------------------------------------
    # 11. ON-TIME DELIVERY
    # --------------------------------------------------

    o["ontime"] = (
        o.delivered_minutes
        <= o.promised_minutes
    ).astype(float)

    o.drop(
        columns=[
            "delivered_minutes",
            "promised_minutes"
        ],
        inplace=True
    )

    gc.collect()

    # --------------------------------------------------
    # 12. NIGHT STORE COST
    # --------------------------------------------------

    END = o.date.max()

    on = stores[
        stores.night_enabled.astype(str).str.lower()
        == "true"
    ][
        ["store_id", "city"]
    ].copy()

    del stores

    # Create one row per enabled store per date.
    grid = on.merge(
        pd.DataFrame({
            "date": pd.date_range(
                LAUNCH,
                END
            )
        }),
        how="cross"
    )

    del on

    # Count night orders for each store and date.
    n = (
        o[o.night & o.since]
        .groupby(
            ["store_id", "date"]
        )
        .size()
        .rename("n")
    )

    grid = (
        grid.join(
            n,
            on=["store_id", "date"]
        )
        .fillna({
            "n": 0
        })
    )

    del n

    # Cost per enabled store per night.
    cost = float(
        sheet[
            "night_store_cost_per_store_per_night_inr"
        ]
    )

    grid["per"] = (
        cost
        / grid.n.where(grid.n > 0)
    )

    # Attach store cost to orders.
    o = o.join(
        grid.set_index(
            ["store_id", "date"]
        )["per"],
        on=[
            "store_id",
            "date"
        ]
    )

    o["store_cost"] = (
        o.per.where(
            o.night & o.since,
            0
        )
        .fillna(0)
    )

    # --------------------------------------------------
    # 13. CONTRIBUTION MARGIN
    # --------------------------------------------------

    o["margin"] = (
        o.variable
        - o.store_cost
    )

    # --------------------------------------------------
    # 14. EXPERIMENT GROUP ASSIGNMENT
    # --------------------------------------------------

    group_map = (
        ASSIGN
        .set_index("customer_id")
        ["experiment_group"]
    )

    o["group"] = (
        o.customer_id.map(group_map)
    )

    del group_map

    # --------------------------------------------------
    # 15. EMPTY STORE COST
    # --------------------------------------------------

    EMPTY_COST = (
        grid[grid.n == 0]
        .assign(
            cost=cost
        )[
            [
                "city",
                "date",
                "cost"
            ]
        ]
    )

    COST_ALL = len(grid) * cost

    # Main dashboard dataset.
    O = o

    # Release temporary objects.
    del o, grid, sheet

    gc.collect()

    # --------------------------------------------------
    # 16. SUMMARY
    # --------------------------------------------------

    s = O[O.since]

    print(
        f"Night store cost since launch: "
        f"{COST_ALL:,.0f}"
    )

    print(
        f"Delivered orders: {len(O):,} | "
        f"since launch night margin/order: "
        f"{s[s.night].margin.sum() / max(s.night.sum(), 1):.2f}"
    )

    # --------------------------------------------------
    # 17. CROSS-CHECK WITH ECONOMICS REPORT
    # --------------------------------------------------

    try:

        p = (
            pd.read_csv(
                find("period_economics.csv", root)
            )
            .set_index("period")
        )

        for name, part in (
            ("Day", s[~s.night]),
            ("Night", s[s.night])
        ):

            ok = (
                len(part)
                == p.total_orders[name]
            )

            m = (
                part.margin.sum()
                - (
                    EMPTY_COST.cost.sum()
                    if name == "Night"
                    else 0
                )
            )

            ok = (
                ok
                and abs(
                    m
                    - p.total_contribution_margin[name]
                ) < 1
            )

            print(
                f"  check {name}: "
                f"orders {len(part):,} "
                f"(report {p.total_orders[name]:,}), "
                f"margin {m:,.0f} "
                f"(report {p.total_contribution_margin[name]:,.0f}) "
                f"-> {'MATCH' if ok else 'MISMATCH'}"
            )

    except SystemExit:

        pass

    del s

    gc.collect()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def num(x, d=2):

    if x is None or pd.isna(x) or np.isinf(x):
        return None

    return round(float(x), d)


def stats(x, empty=0.0):

    n = len(x)

    if not n:

        return dict(
            orders=0,
            gmv=0,
            net=0,
            aov=None,
            margin=num(-empty),
            mpo=None,
            ontime=None,
            refund=None
        )

    g = x.gmv.sum()

    rf = x.refund.sum()

    m = x.margin.sum() - empty

    return dict(
        orders=n,
        gmv=num(g),
        net=num(g - rf),
        aov=num(g / n),
        margin=num(m),
        mpo=num(m / n),
        ontime=num(100 * x.ontime.mean()),
        refund=num(100 * rf / g if g else None)
    )


# --------------------------------------------------
# DATA FILTERING
# --------------------------------------------------

def select(
    city="All",
    hour="All",
    period="since",
    group="All"
):

    x = O

    if city != "All":
        x = x[x.city == city]

    if group != "All":
        x = x[x.group == group]

    if period == "since":

        x = x[x.since]

    elif period == "last4":

        x = x[
            x.date > END - pd.Timedelta(days=28)
        ]

    if hour == "Night":

        x = x[x.night]

    elif hour == "Day":

        x = x[~x.night]

    elif hour != "All":

        x = x[x.hour == int(hour)]

    return x


def empty_cost(
    city,
    hour,
    period,
    group
):

    if hour not in ("All", "Night") or group != "All":
        return 0.0

    e = (
        EMPTY_COST
        if city == "All"
        else EMPTY_COST[
            EMPTY_COST.city == city
        ]
    )

    if period == "last4":

        e = e[
            e.date > END - pd.Timedelta(days=28)
        ]

    return float(e.cost.sum())


# --------------------------------------------------
# CUSTOMER ANALYSIS
# --------------------------------------------------

def repeat_rate(x):

    c = (
        x[x.night & x.since]
        .groupby("customer_id")
        .size()
    )

    return (
        num(100 * (c >= 2).mean())
        if len(c)
        else None
    )


# --------------------------------------------------
# EXPERIMENT ANALYSIS
# --------------------------------------------------

def experiment(city):

    x = (
        O[O.since]
        if city == "All"
        else O[
            O.since & (O.city == city)
        ]
    )

    users = ASSIGN

    if city != "All":

        cust = find(
            "customers.csv",
            ROOT
        )

        c = pd.read_csv(
            cust,
            usecols=[
                "customer_id",
                "city"
            ]
        )

        users = users[
            users.customer_id.isin(
                c.customer_id[
                    c.city == city
                ]
            )
        ]

        del c

    night = x[x.night]

    per = (
        night.groupby("customer_id")
        .size()
    )

    out = {}

    arr = {}

    for g in (
        "control",
        "free_delivery"
    ):

        ids = users.customer_id[
            users.experiment_group == g
        ]

        v = (
            per.reindex(
                ids,
                fill_value=0
            )
            .to_numpy(float)
        )

        arr[g] = v

        part = night[
            night.group == g
        ]

        out[g] = dict(

            users=len(v),

            perUser=num(
                v.mean() if len(v) else None,
                4
            ),

            buyers=num(
                100 * (v > 0).mean()
                if len(v)
                else None
            ),

            aov=num(part.gmv.mean()),

            mpo=num(part.margin.mean()),

            total=num(part.margin.sum())
        )

    a = arr["control"]

    b = arr["free_delivery"]

    if (
        len(a) > 1
        and len(b) > 1
        and a.mean()
    ):

        diff = b.mean() - a.mean()

        se = np.sqrt(
            a.var(ddof=1) / len(a)
            + b.var(ddof=1) / len(b)
        )

        out.update(

            lift=num(
                100 * diff / a.mean()
            ),

            lo=num(
                100 * (
                    diff - 1.96 * se
                ) / a.mean()
            ),

            hi=num(
                100 * (
                    diff + 1.96 * se
                ) / a.mean()
            )
        )

        out["sig"] = bool(
            abs(diff) > 1.96 * se
        )

    return out


# --------------------------------------------------
# DAYTIME CUSTOMER ANALYSIS
# --------------------------------------------------

def daytime(city):

    x = (
        O
        if city == "All"
        else O[O.city == city]
    )

    ids = set(
        x[
            x.night & x.since
        ].customer_id
    )

    res = []

    for label, part, weeks in (

        (
            "Before launch",
            x[~x.since & ~x.night],
            8
        ),

        (
            "After launch",
            x[x.since & ~x.night],
            8
        )

    ):

        per = (
            part.groupby("customer_id")
            .size()
        )

        everyone = pd.Index(
            x.customer_id.unique()
        )

        v = per.reindex(
            everyone,
            fill_value=0
        )

        m = everyone.isin(ids)

        res.append(
            dict(
                label=label,

                night=num(
                    v[m].mean()
                ),

                others=num(
                    v[~m].mean()
                )
            )
        )

    return res


# --------------------------------------------------
# DEMAND FORECAST
# --------------------------------------------------

def forecast(city):

    x = (

        O[
            O.night & O.since
        ]

        if city == "All"

        else O[
            O.night
            & O.since
            & (O.city == city)
        ]

    )

    wk = (
        (x.date - LAUNCH).dt.days // 7
    )

    full = (
        (END - LAUNCH).days + 1
    ) // 7

    y = (
        wk.value_counts()
        .reindex(
            range(full),
            fill_value=0
        )
        .sort_index()
        .to_numpy(float)
    )

    if len(y) < 3:

        return dict(
            actual=[],
            next=[]
        )

    slope, base = np.polyfit(
        np.arange(len(y)),
        y,
        1
    )

    return dict(

        actual=[
            int(v)
            for v in y
        ],

        next=[
            int(max(0, base + slope * i))
            for i in range(
                len(y),
                len(y) + 4
            )
        ]
    )


# --------------------------------------------------
# MAIN DASHBOARD DATA
# --------------------------------------------------

@lru_cache(maxsize=16)
def dashboard(
    city="All",
    hour="All",
    period="since",
    group="All"
):

    x = select(
        city,
        hour,
        period,
        group
    )

    k = stats(
        x,
        empty_cost(
            city,
            hour,
            period,
            group
        )
    )

    k["repeat"] = repeat_rate(x)

    delta = {}

    if period == "since":

        cut = END - pd.Timedelta(days=28)

        a = stats(
            x[x.date > cut]
        )

        b = stats(
            x[x.date <= cut]
        )

        for f in (
            "orders",
            "gmv",
            "aov",
            "mpo"
        ):

            if (
                a[f] is not None
                and b[f]
            ):

                delta[f] = num(
                    100 * (
                        a[f] - b[f]
                    ) / abs(b[f]),
                    1
                )

        if (
            a["ontime"] is not None
            and b["ontime"] is not None
        ):

            delta["ontime"] = num(
                a["ontime"] - b["ontime"],
                1
            )

    # --------------------------------------------------
    # DAY AND NIGHT SUMMARY
    # --------------------------------------------------

    base = select(
        city,
        "All",
        period,
        group
    )

    night = stats(
        base[base.night],
        empty_cost(
            city,
            "Night",
            period,
            group
        )
    )

    day = stats(
        base[~base.night]
    )

    # --------------------------------------------------
    # CITY PERFORMANCE
    # --------------------------------------------------

    cities = []

    allc = select(
        "All",
        hour,
        period,
        group
    )

    for c, part in allc.groupby("city"):

        nb = select(
            c,
            "Night",
            period,
            group
        )

        cities.append(
            dict(
                name=c,

                **stats(
                    part,
                    empty_cost(
                        c,
                        hour,
                        period,
                        group
                    )
                ),

                nightShare=num(
                    100 * part.night.mean()
                ),

                night=stats(
                    nb,
                    empty_cost(
                        c,
                        "Night",
                        period,
                        group
                    )
                )
            )
        )

    # --------------------------------------------------
    # NIGHT HOURLY PERFORMANCE
    # --------------------------------------------------

    nx = base[base.night]

    hours = [

        dict(
            name=HOURS[h],

            **stats(
                nx[nx.hour == h]
            )
        )

        for h in range(4)

    ]

    # --------------------------------------------------
    # BREAK-EVEN ANALYSIS
    # --------------------------------------------------

    s = O[
        O.since & O.night
    ]

    econ = []

    cost_city = (

        s.groupby("city").store_cost.sum()

        + EMPTY_COST.groupby("city")
        .cost.sum()
        .reindex(
            s.city.unique(),
            fill_value=0
        )

    )

    nights = (
        (END - LAUNCH).days + 1
    )

    for c, part in s.groupby("city"):

        var = part.variable.mean()

        sc = cost_city[c]

        stores_n = part.store_id.nunique()

        unit = (
            sc / (stores_n * nights)
        )

        econ.append(
            dict(

                name=c,

                variable=num(var),

                perNight=num(
                    len(part) / (
                        stores_n * nights
                    ),
                    1
                ),

                breakeven=num(
                    unit / var
                    if var > 0
                    else None,
                    1
                ),

                total=num(
                    part.variable.sum() - sc
                )
            )
        )

    # --------------------------------------------------
    # FINAL DASHBOARD RESPONSE
    # --------------------------------------------------

    return dict(

        kpi=k,

        delta=delta,

        night=night,

        day=day,

        cities=cities,

        hours=hours,

        econ=econ,

        share=num(
            100 * len(nx) / len(base)
            if len(base)
            else None
        ),

        exp=experiment(city),

        daytime=daytime(city),

        forecast=forecast(city),

        end=str(END.date()),

        dupes=DUPES,

        utc=UTC_ROWS,

        total=len(O)
    )


# --------------------------------------------------
# CURRENCY FORMATTING
# --------------------------------------------------

def inr(v):

    if v is None:
        return "—"

    a = abs(v)

    s = "-" if v < 0 else ""

    if a >= 1e7:

        return (
            f"{s}₹{a / 1e7:.2f} Cr"
        )

    if a >= 1e5:

        return (
            f"{s}₹{a / 1e5:.2f} L"
        )

    return (
        f"{s}₹{a:,.2f}"
    )


# --------------------------------------------------
# OFFLINE DATA CHATBOT
# --------------------------------------------------

def offline(q):

    q = q.lower()

    d = dashboard()

    names = [
        c["name"]
        for c in d["cities"]
    ]

    alias = {
        "bangalore": "Bengaluru",
        "gurgaon": "Gurugram"
    }

    city = next(

        (
            c for c in names
            if c.lower() in q
        ),

        next(

            (
                v for a, v in alias.items()
                if a in q and v in names
            ),

            None
        )
    )

    if city:

        d = dashboard(city)

    where = city or "All cities"

    has = lambda *w: any(

        re.search(
            r"\b(?:%s)" % i,
            q
        )

        for i in w
    )

    low = has(
        "lowest",
        "least",
        "worst",
        "minimum"
    )

    # --------------------------------------------------
    # GREETING AND HELP
    # --------------------------------------------------

    if has(
        "hi\\b",
        "hello",
        "hey",
        "help"
    ):

        return (

            "Hello! Ask me about orders, GMV, AOV, margin, "

            "on-time delivery, refunds, repeat rate, "

            "the free delivery experiment, the forecast "

            "or break-even. You can add a city, or say night or day."

        )

    # --------------------------------------------------
    # EXPERIMENT QUESTIONS
    # --------------------------------------------------

    if has(
        "experiment",
        "free",
        "lift",
        "control"
    ):

        e = d["exp"]

        return (

            f"{where}: night orders per user were "

            f"{e['control']['perUser']} in control and "

            f"{e['free_delivery']['perUser']} with free delivery. "

            f"Lift {e.get('lift')}% "

            f"(95% CI {e.get('lo')}% to {e.get('hi')}%), "

            f"{'statistically significant' if e.get('sig') else 'not statistically significant'}. "

            f"Night margin per order: "

            f"control {inr(e['control']['mpo'])}, "

            f"free delivery {inr(e['free_delivery']['mpo'])}."

        )

    # --------------------------------------------------
    # FORECAST QUESTIONS
    # --------------------------------------------------

    if has(
        "forecast",
        "predict",
        "next",
        "upcoming"
    ):

        return (

            f"{where}: night orders for the next 4 weeks "

            f"(simple linear trend) are about "

            f"{', '.join(f'{v:,}' for v in d['forecast']['next'])}."

        )

    # --------------------------------------------------
    # BREAK-EVEN AND RECOMMENDATIONS
    # --------------------------------------------------

    if has(
        "break",
        "recommend",
        "should",
        "close",
        "continue",
        "suggest",
        "why",
        "improve",
        "fix"
    ):

        rows = "; ".join(

            f"{e['name']}: {e['perNight']} orders per store per night, "

            f"needs {e['breakeven']}"

            for e in d["econ"]

        )

        return (

            f"Night contribution margin since launch is "

            f"{inr(d['night']['margin'])}. "

            f"Break-even check: {rows}."

        )

    # --------------------------------------------------
    # REPEAT RATE
    # --------------------------------------------------

    if has("repeat"):

        return (

            f"{where}: night repeat rate is "

            f"{dashboard(city or 'All')['kpi']['repeat']}%."

        )

    # --------------------------------------------------
    # METRIC IDENTIFICATION
    # --------------------------------------------------

    metric = (

        ("refund", "Refund rate")

        if has("refund")

        else ("ontime", "On-time delivery")

        if has(
            "on.?time",
            "late",
            "delivery time"
        )

        else ("aov", "Average order value")

        if has(
            "aov",
            "average order",
            "basket"
        )

        else ("mpo", "Margin per order")

        if has(
            "margin per",
            "per order"
        )

        else ("margin", "Total contribution margin")

        if has(
            "margin",
            "profit",
            "loss",
            "money",
            "los"
        )

        else ("gmv", "GMV")

        if has(
            "gmv",
            "sales",
            "revenue"
        )

        else ("orders", "Orders")

        if has("order")

        else None

    )

    if not metric:

        return (

            "Sorry, I can't answer that yet. "

            "Try orders, GMV, AOV, margin, on-time, refunds, "

            "repeat rate, experiment, forecast or break-even."

        )

    if (

        metric[0] == "margin"

        and not city

        and not has("total")

        and has(
            "which",
            "city",
            "cities",
            "highest",
            "lowest",
            "best",
            "worst",
            "rank"
        )

    ):

        metric = (
            "mpo",
            "Margin per order"
        )

    key, label = metric

    def f(v):

        if v is None:
            return "not available"

        if key in (
            "aov",
            "mpo",
            "gmv",
            "margin"
        ):

            return inr(v)

        return (

            f"{v}%"

            if key in (
                "refund",
                "ontime"
            )

            else f"{v:,}"

        )

    night = has("night")

    day = has(
        "day\\b",
        "daytime"
    )

    # --------------------------------------------------
    # CITY RANKING
    # --------------------------------------------------

    if (

        not city

        and has(
            "which",
            "city",
            "cities",
            "highest",
            "lowest",
            "best",
            "worst",
            "top",
            "rank"
        )

    ):

        get = lambda c: (

            c["night"][key]

            if night

            else c[key]

        )

        rank = sorted(

            [
                c for c in d["cities"]
                if get(c) is not None
            ],

            key=get,

            reverse=not low

        )

        return (

            f"{rank[0]['name']} has the "

            f"{'lowest' if low else 'highest'} "

            f"{label.lower()}"

            f"{' at night' if night else ''}: "

            f"{f(get(rank[0]))}. "

            "Ranking: "

            + ", ".join(

                f"{c['name']} {f(get(c))}"

                for c in rank

            )

            + "."

        )

    # --------------------------------------------------
    # NIGHT AND DAY COMPARISON
    # --------------------------------------------------

    n = d["night"][key]

    y = d["day"][key]

    if night and not day:

        return (

            f"{where}, night since launch. "

            f"{label}: {f(n)}."

        )

    if day and not night:

        return (

            f"{where}, day since launch. "

            f"{label}: {f(y)}."

        )

    total = ""

    if key in (
        "orders",
        "gmv",
        "margin"
    ):

        total = (

            f"total "

            f"{f(round(n + y, 2) if key != 'orders' else n + y)}, "

        )

    return (

        f"{where} since launch. "

        f"{label}: {total}"

        f"night {f(n)}, day {f(y)}."

    )


# --------------------------------------------------
# HTTP SERVER
# --------------------------------------------------

class Handler(BaseHTTPRequestHandler):

    def send(
        self,
        body,
        kind,
        code=200
    ):

        self.send_response(code)

        self.send_header(
            "Content-Type",
            kind
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(body)

    def do_GET(self):

        u = urlparse(self.path)

        try:

            # Dashboard HTML
            if u.path == "/":

                self.send(

                    (
                        HERE / "night_owl.html"
                    ).read_bytes(),

                    "text/html; charset=utf-8"

                )

            # Background image
            elif u.path == "/bg.png":

                self.send(

                    (
                        HERE
                        / "assets"
                        / "background.png"
                    ).read_bytes(),

                    "image/png"

                )

            # Dashboard data API
            elif u.path == "/api/data":

                p = {

                    k: v[0]

                    for k, v in parse_qs(
                        u.query
                    ).items()

                    if k in (
                        "city",
                        "hour",
                        "period",
                        "group"
                    )

                }

                result = dashboard(**p)

                self.send(

                    json.dumps(
                        result
                    ).encode(),

                    "application/json"

                )

                del result

            # Offline chatbot API
            elif u.path == "/api/ask":

                a = offline(

                    parse_qs(
                        u.query
                    ).get(
                        "q",
                        [""]
                    )[0][:500]

                )

                self.send(

                    json.dumps({
                        "answer": a
                    }).encode(),

                    "application/json"

                )

            # Unknown endpoint
            else:

                self.send(
                    b"not found",
                    "text/plain",
                    404
                )

        except Exception as e:

            print(
                "Error:",
                repr(e)
            )

            self.send(

                json.dumps({
                    "error": repr(e)
                }).encode(),

                "application/json",

                500

            )

    def log_message(self, *a):
        pass


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        default=str(HERE.parent)
    )

    ap.add_argument(
        "--port",
        type=int,
        default=8050
    )

    ap.add_argument(
        "--no-browser",
        action="store_true"
    )

    a = ap.parse_args()

    ROOT = Path(a.root).resolve()

    # Load and prepare data.
    load(ROOT)

    # --------------------------------------------------
    # RENDER DEPLOYMENT CONFIGURATION
    # --------------------------------------------------

    render_port = os.environ.get("PORT")

    if render_port:

        host = "0.0.0.0"

        port = int(render_port)

    else:

        host = "127.0.0.1"

        # Find an available local port.
        def busy(port):

            with socket.socket() as s:

                return s.connect_ex(
                    ("127.0.0.1", port)
                ) == 0

        port = next(

            (
                n for n in range(
                    a.port,
                    a.port + 10
                )

                if not busy(n)

            ),

            a.port

        )

    # --------------------------------------------------
    # START SERVER
    # --------------------------------------------------

    server = ThreadingHTTPServer(
        (host, port),
        Handler
    )

    server.daemon_threads = True

    url = f"http://{host}:{port}"

    print(
        f"\nDashboard running at: {url} "
        f"(press Ctrl+C to stop)"
    )

    # Open browser only for local execution.
    if not a.no_browser and not render_port:

        webbrowser.open(url)

    server.serve_forever()