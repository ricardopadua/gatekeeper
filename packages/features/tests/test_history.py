"""History features must be point-in-time: a transaction never sees the future."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from gk_features import HistoryState, history_features

T0 = datetime(2026, 11, 1, 15, 0, tzinfo=timezone.utc)


def tx(minutes: float, payer="A", payee="X", device="d1", amount=10_000, lat=-3.73, lon=-38.52) -> dict:
    return {"created_at": T0 + timedelta(minutes=minutes), "payer": payer, "payee": payee,
            "device": device, "amount": amount, "lat": lat, "lon": lon}


def frame(txs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame({
        "created_at": [t["created_at"].isoformat() for t in txs],
        "payer_document": [t["payer"] for t in txs],
        "payee_key": [t["payee"] for t in txs],
        "device_id": [t["device"] for t in txs],
        "amount_cents": [t["amount"] for t in txs],
        "device_geo_lat": [t["lat"] for t in txs],
        "device_geo_lon": [t["lon"] for t in txs],
    })


def test_first_transaction_has_no_history():
    f = HistoryState().score_then_update(tx(0))
    assert f["tx_last_10min"] == 0
    assert f["new_payee"] == 0 and f["new_device"] == 0
    assert f["amount_vs_median"] == 1.0


def test_velocity_counts_only_previous_transactions_in_window():
    state = HistoryState()
    for m in (0, 2, 4, 30):
        f = state.score_then_update(tx(m))
    assert f["tx_last_10min"] == 0  # 30 min later: earlier ones are out of the window
    assert f["tx_last_1h"] == 3
    assert f["same_payee_last_3h"] == 3


def test_fan_in_device_sharing_and_new_payee():
    state = HistoryState()
    state.score_then_update(tx(0, payer="A", payee="M", device="shared"))
    state.score_then_update(tx(1, payer="B", payee="M", device="shared"))
    state.score_then_update(tx(2, payer="C", payee="Y", device="c1"))
    f = state.score_then_update(tx(3, payer="C", payee="M", device="shared"))
    assert f["payee_payers_24h"] == 2  # A and B already paid M
    assert f["device_other_payers"] == 2  # A and B used this device
    assert f["new_payee"] == 1 and f["new_device"] == 1


def test_features_do_not_change_when_future_rows_are_added():
    past = [tx(0), tx(1, amount=20_000), tx(5, payee="Y")]
    future = [tx(6, payee="Y"), tx(7, payer="B", payee="Y", device="d1")]
    before = history_features(frame(past))
    after = history_features(frame(past + future)).iloc[: len(past)]
    pd.testing.assert_frame_equal(before, after)


def test_impossible_travel_speed():
    state = HistoryState()
    state.score_then_update(tx(0, lat=-3.73, lon=-38.52))  # Fortaleza
    f = state.score_then_update(tx(30, lat=-23.55, lon=-46.63))  # Sao Paulo, 30 min later
    assert f["km_from_last"] > 2000
    assert f["km_per_hour"] > 4000
