"""History features: what a single transaction cannot tell, but the past can.

Point-in-time rule: each transaction is scored with the state built from
the transactions *before* it, and only then added to the state. Computing
them with the whole dataset at once would let the model peek at the future
(data leakage) and would not match what the gate can know in production.

`HistoryState` is written as a stream on purpose: training replays the
dataset in time order through it, and the gate will keep the same state
(in Redis) and call the same logic per request.
"""

import math
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

HISTORY_FEATURES = [
    "tx_last_10min",
    "tx_last_1h",
    "amount_vs_median",
    "new_payee",
    "new_device",
    "device_other_payers",
    "payee_payers_24h",
    "same_payee_last_3h",
    "km_from_last",
    "km_per_hour",
    "night",
]

BRT = timezone(timedelta(hours=-3))
DAY = timedelta(hours=24)


@dataclass
class HistoryState:
    """Everything we remember about the past, per payer / device / payee."""

    payer_times: dict = field(default_factory=lambda: defaultdict(deque))
    payer_amounts: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=50)))
    payer_payees: dict = field(default_factory=lambda: defaultdict(set))
    payer_devices: dict = field(default_factory=lambda: defaultdict(set))
    payer_last_geo: dict = field(default_factory=dict)
    device_payers: dict = field(default_factory=lambda: defaultdict(set))
    payee_events: dict = field(default_factory=lambda: defaultdict(deque))
    pair_times: dict = field(default_factory=lambda: defaultdict(deque))

    def score_then_update(self, tx: dict) -> dict:
        """Features for `tx` from the past only, then remember `tx`."""
        features = self._features(tx)
        self._update(tx)
        return features

    def _features(self, tx: dict) -> dict:
        at: datetime = tx["created_at"]
        payer, payee, device = tx["payer"], tx["payee"], tx["device"]

        times = _expire(self.payer_times[payer], at - DAY)
        pair = _expire(self.pair_times[(payer, payee)], at - timedelta(hours=3))
        events = self.payee_events[payee]
        while events and events[0][0] < at - DAY:
            events.popleft()

        amounts = self.payer_amounts[payer]
        median = statistics.median(amounts) if amounts else None
        known_devices = self.payer_devices[payer]

        km, kmh = 0.0, 0.0
        if last := self.payer_last_geo.get(payer):
            last_at, last_lat, last_lon = last
            km = _haversine_km(last_lat, last_lon, tx["lat"], tx["lon"])
            hours = max((at - last_at).total_seconds() / 3600, 1 / 60)
            kmh = min(km / hours, 5_000.0)

        local_hour = at.astimezone(BRT).hour
        return {
            "tx_last_10min": sum(t >= at - timedelta(minutes=10) for t in times),
            "tx_last_1h": sum(t >= at - timedelta(hours=1) for t in times),
            "amount_vs_median": tx["amount"] / median if median else 1.0,
            "new_payee": int(bool(self.payer_payees[payer]) and payee not in self.payer_payees[payer]),
            "new_device": int(bool(known_devices) and device not in known_devices),
            "device_other_payers": len(self.device_payers[device] - {payer}),
            "payee_payers_24h": len({p for _, p in events if p != payer}),
            "same_payee_last_3h": len(pair),
            "km_from_last": km,
            "km_per_hour": kmh,
            "night": int(local_hour >= 22 or local_hour < 5),
        }

    def _update(self, tx: dict) -> None:
        at, payer, payee, device = tx["created_at"], tx["payer"], tx["payee"], tx["device"]
        self.payer_times[payer].append(at)
        self.payer_amounts[payer].append(tx["amount"])
        self.payer_payees[payer].add(payee)
        self.payer_devices[payer].add(device)
        self.payer_last_geo[payer] = (at, tx["lat"], tx["lon"])
        self.device_payers[device].add(payer)
        self.payee_events[payee].append((at, payer))
        self.pair_times[(payer, payee)].append(at)


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replays `df` in time order through a fresh `HistoryState`.
    Returns one row of history features per transaction, aligned to `df.index`."""
    created = pd.to_datetime(df["created_at"], utc=True)
    order = created.sort_values(kind="stable").index
    state = HistoryState()
    rows = {}
    for i in order:
        rows[i] = state.score_then_update(
            {
                "created_at": created[i].to_pydatetime(),
                "payer": df.at[i, "payer_document"],
                "payee": df.at[i, "payee_key"],
                "device": df.at[i, "device_id"],
                "amount": df.at[i, "amount_cents"],
                "lat": df.at[i, "device_geo_lat"],
                "lon": df.at[i, "device_geo_lon"],
            }
        )
    return pd.DataFrame.from_dict(rows, orient="index").loc[df.index, HISTORY_FEATURES]


def _expire(times: deque, before: datetime) -> deque:
    while times and times[0] < before:
        times.popleft()
    return times


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
