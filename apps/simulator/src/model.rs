//! Rust mirror of `schemas/pix-transaction.schema.json` and
//! `schemas/pix-label.schema.json`. The contract test in `tests/` validates
//! generated output against those schemas, so drift breaks the build.

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: &str = "1.0";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transaction {
    pub schema_version: String,
    pub end_to_end_id: String,
    pub created_at: DateTime<Utc>,
    pub amount_cents: u64,
    pub initiation: Initiation,
    pub payer: Payer,
    pub payee: Payee,
    pub device: Device,
    pub session: Session,
    pub network: Network,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Initiation {
    Manual,
    DictKey,
    StaticQr,
    DynamicQr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Payer {
    pub document: String,
    pub account_id: String,
    pub account_opened_at: NaiveDate,
    pub birth_date: NaiveDate,
    pub balance_cents: u64,
    pub password_changed_at: Option<DateTime<Utc>>,
    pub limit_changed_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Payee {
    pub key: String,
    pub key_type: KeyType,
    pub key_created_at: DateTime<Utc>,
    pub document: String,
    pub person_type: PersonType,
    pub ispb: String,
    pub account_opened_at: NaiveDate,
    pub fraud_marks: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KeyType {
    Cpf,
    Cnpj,
    Phone,
    Email,
    Evp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PersonType {
    Natural,
    Legal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Device {
    pub id: String,
    pub platform: Platform,
    pub is_emulator: bool,
    pub is_rooted: bool,
    pub remote_access_active: bool,
    pub on_call: bool,
    pub sim_changed_at: Option<DateTime<Utc>>,
    pub geo: Geo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Platform {
    Android,
    Ios,
    Web,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Geo {
    pub lat: f64,
    pub lon: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub started_at: DateTime<Utc>,
    pub key_input: KeyInput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KeyInput {
    Typed,
    Pasted,
    Qr,
    Contact,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Network {
    pub ip: String,
    pub ip_country: String,
    pub is_vpn: bool,
}

/// Ground truth, known only by the simulator. Never sent to the gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Label {
    pub end_to_end_id: String,
    pub is_fraud: bool,
    pub scenario: Scenario,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Scenario {
    Legit,
    LegitTravel,
    LegitNewDevice,
    LegitHighAmount,
    LegitNight,
    LegitNewPayee,
    AccountTakeover,
    SocialEngineering,
    FakeCallCenter,
    SimSwap,
    MuleAccount,
    Burst,
    Structuring,
    AmountAnomaly,
}

impl Scenario {
    /// Fraud scenarios.
    pub const FRAUD: [Scenario; 8] = [
        Scenario::AccountTakeover,
        Scenario::SocialEngineering,
        Scenario::FakeCallCenter,
        Scenario::SimSwap,
        Scenario::MuleAccount,
        Scenario::Burst,
        Scenario::Structuring,
        Scenario::AmountAnomaly,
    ];

    /// Legitimate but suspicious-looking scenarios ("false-positive bait").
    pub const BAIT: [Scenario; 5] = [
        Scenario::LegitTravel,
        Scenario::LegitNewDevice,
        Scenario::LegitHighAmount,
        Scenario::LegitNight,
        Scenario::LegitNewPayee,
    ];

    pub fn is_fraud(self) -> bool {
        Self::FRAUD.contains(&self)
    }
}
