//! Normal (legitimate) behavior. Every scenario starts from a normal
//! transaction and changes only the signals it is about, so fraud and bait
//! differ from the baseline in realistic, partial ways.

use chrono::{DateTime, Duration, FixedOffset, Utc};
use rand::RngExt;
use rand::seq::IndexedRandom;
use rand_distr::{Distribution, LogNormal};

use crate::SimRng;
use crate::model::{
    Device, Initiation, KeyInput, Network, Payee, Payer, SCHEMA_VERSION, Session, Transaction,
};
use crate::world::{HOME_CITIES, OUR_ISPB, World, jitter};

/// Brasilia time (UTC-3), used for "active hours" and night-time.
pub fn brt() -> FixedOffset {
    FixedOffset::west_opt(3 * 3600).unwrap()
}

/// Deterministic, unique identifiers.
#[derive(Default)]
pub struct Ids {
    next: u64,
}

impl Ids {
    fn bump(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Pix E2E ID: 'E' + ISPB (8) + yyyyMMddHHmm (12) + 11 alphanumeric chars.
    pub fn end_to_end_id(&mut self, at: DateTime<Utc>) -> String {
        format!("E{OUR_ISPB}{}{:011}", at.format("%Y%m%d%H%M"), self.bump())
    }

    pub fn session_id(&mut self) -> String {
        format!("ses_{:010}", self.bump())
    }
}

/// A legitimate Pix from `customer` at `at`.
pub fn normal(
    world: &World,
    customer: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let c = &world.customers[customer];

    let (payee, frequent) = if !c.frequent_payees.is_empty() && rng.random_bool(0.85) {
        (
            world.payees[*c.frequent_payees.choose(rng).unwrap()].clone(),
            true,
        )
    } else {
        (world.payees.choose(rng).unwrap().clone(), false)
    };

    let key_input = if frequent {
        pick(
            rng,
            &[
                (KeyInput::Contact, 70),
                (KeyInput::Typed, 15),
                (KeyInput::Pasted, 15),
            ],
        )
    } else {
        pick(
            rng,
            &[
                (KeyInput::Typed, 40),
                (KeyInput::Pasted, 30),
                (KeyInput::Qr, 30),
            ],
        )
    };
    let initiation = match key_input {
        KeyInput::Qr => pick(
            rng,
            &[(Initiation::StaticQr, 40), (Initiation::DynamicQr, 60)],
        ),
        _ if rng.random_bool(0.03) => Initiation::Manual,
        _ => Initiation::DictKey,
    };

    let balance_cents = (c.balance_cents as f64 * rng.random_range(0.5..1.5)) as u64;
    let amount_cents = typical_amount(rng, c.typical_amount_cents).min(balance_cents.max(100));
    let session_started = at - Duration::seconds(rng.random_range(20..900));

    Transaction {
        schema_version: SCHEMA_VERSION.to_string(),
        end_to_end_id: ids.end_to_end_id(at),
        created_at: at,
        amount_cents,
        initiation,
        payer: Payer {
            document: c.document.clone(),
            account_id: c.account_id.clone(),
            account_opened_at: c.account_opened_at,
            birth_date: c.birth_date,
            balance_cents,
            password_changed_at: c.password_changed_at,
            limit_changed_at: c.limit_changed_at,
        },
        payee,
        device: Device {
            id: c.device_id.clone(),
            platform: c.platform,
            is_emulator: false,
            is_rooted: rng.random_bool(0.02),
            remote_access_active: false,
            // Noise: honest people sometimes pay while on the phone.
            on_call: rng.random_bool(0.03),
            sim_changed_at: c.sim_changed_at,
            geo: jitter(rng, HOME_CITIES[c.home].geo, 0.05),
        },
        session: Session {
            id: ids.session_id(),
            started_at: session_started,
            key_input,
        },
        network: Network {
            ip: c.ip.clone(),
            ip_country: "BR".to_string(),
            // Noise: some honest customers use a VPN.
            is_vpn: rng.random_bool(0.01),
        },
    }
}

/// Amount around the customer's median (log-normal: mostly close, sometimes higher).
pub fn typical_amount(rng: &mut SimRng, median_cents: f64) -> u64 {
    let dist = LogNormal::new(median_cents.ln(), 0.6).unwrap();
    (dist.sample(rng).round() as u64).max(100)
}

/// Picks a value with integer weights.
pub fn pick<T: Copy>(rng: &mut SimRng, options: &[(T, u32)]) -> T {
    options.choose_weighted(rng, |(_, w)| *w).unwrap().0
}

/// Returns a payee the customer has never paid before (not in frequent list).
pub fn new_legit_payee(world: &World, customer: usize, rng: &mut SimRng) -> Payee {
    let c = &world.customers[customer];
    loop {
        let i = rng.random_range(0..world.payees.len());
        if !c.frequent_payees.contains(&i) {
            return world.payees[i].clone();
        }
    }
}
