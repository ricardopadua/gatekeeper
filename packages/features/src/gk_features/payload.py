"""Features read from a single transaction (no history needed)."""

import pandas as pd

PAYLOAD_FEATURES = [
    "amount_reais",
    "amount_to_balance",
    "on_call",
    "remote_access",
    "emulator",
    "rooted",
    "vpn",
    "key_pasted",
    "session_seconds",
    "payee_fraud_marks",
    "payee_key_age_days",
    "payee_account_age_days",
    "password_changed_days",
    "payer_age_years",
]


def payload_features(df: pd.DataFrame) -> pd.DataFrame:
    """`df` is the flattened transaction table (`payer.document` -> `payer_document`)."""
    created = pd.to_datetime(df["created_at"], utc=True)

    def days(col: str) -> pd.Series:
        return (created - pd.to_datetime(df[col], utc=True)).dt.total_seconds() / 86_400

    out = pd.DataFrame(
        {
            "amount_reais": df["amount_cents"] / 100,
            "amount_to_balance": df["amount_cents"] / df["payer_balance_cents"].clip(lower=1),
            "on_call": df["device_on_call"].astype(int),
            "remote_access": df["device_remote_access_active"].astype(int),
            "emulator": df["device_is_emulator"].astype(int),
            "rooted": df["device_is_rooted"].astype(int),
            "vpn": df["network_is_vpn"].astype(int),
            "key_pasted": (df["session_key_input"] == "PASTED").astype(int),
            "session_seconds": (created - pd.to_datetime(df["session_started_at"], utc=True)).dt.total_seconds(),
            "payee_fraud_marks": df["payee_fraud_marks"],
            "payee_key_age_days": days("payee_key_created_at"),
            "payee_account_age_days": days("payee_account_opened_at"),
            # Never changed -> treat as very old (10 years).
            "password_changed_days": days("payer_password_changed_at").fillna(3650),
            "payer_age_years": days("payer_birth_date") / 365.25,
        },
        index=df.index,
    )
    return out[PAYLOAD_FEATURES]
