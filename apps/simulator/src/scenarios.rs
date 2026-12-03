//! Fraud scenarios and false-positive bait. Each one starts from a normal
//! transaction and changes only the signals it is about.
//!
//! Every fraud signal is applied with probability `SIGNAL_P`, so some frauds
//! hide part of their footprint. Without these hard cases a model would score
//! 100% and teach nothing.

use chrono::{DateTime, Duration, NaiveTime, Timelike, Utc};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::SimRng;
use crate::behavior::{Ids, brt, new_legit_payee, normal, pick};
use crate::model::{KeyInput, Platform, Scenario, Transaction};
use crate::world::{ABROAD_CITIES, HOME_CITIES, World, brazilian_ip, foreign_ip, jitter};

/// Probability that each fraud signal is present.
const SIGNAL_P: f64 = 0.85;

/// Builds the transaction(s) for `scenario`. Multi-step scenarios (burst,
/// structuring) return several transactions sharing the same label.
pub fn build(
    world: &mut World,
    scenario: Scenario,
    customer: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Vec<Transaction> {
    match scenario {
        Scenario::Legit => vec![normal(world, customer, at, rng, ids)],
        Scenario::LegitTravel => vec![legit_travel(world, customer, at, rng, ids)],
        Scenario::LegitNewDevice => vec![legit_new_device(world, customer, at, rng, ids)],
        Scenario::LegitHighAmount => vec![legit_high_amount(world, customer, at, rng, ids)],
        Scenario::LegitNight => vec![legit_night(world, customer, at, rng, ids)],
        Scenario::LegitNewPayee => vec![legit_new_payee(world, customer, at, rng, ids)],
        Scenario::AccountTakeover => vec![account_takeover(world, customer, at, rng, ids)],
        Scenario::SocialEngineering => vec![social_engineering(world, customer, at, rng, ids)],
        Scenario::FakeCallCenter => vec![fake_call_center(world, customer, at, rng, ids)],
        Scenario::SimSwap => vec![sim_swap(world, customer, at, rng, ids)],
        Scenario::MuleAccount => vec![mule_account(world, customer, at, rng, ids)],
        Scenario::Burst => burst(world, customer, at, rng, ids),
        Scenario::Structuring => structuring(world, customer, at, rng, ids),
        Scenario::AmountAnomaly => vec![amount_anomaly(world, customer, at, rng, ids)],
    }
}

fn signal(rng: &mut SimRng) -> bool {
    rng.random_bool(SIGNAL_P)
}

fn mule(world: &World, rng: &mut SimRng) -> crate::model::Payee {
    world.mules.choose(rng).unwrap().clone()
}

/// Large share of the balance: 60% to 100%.
fn drain(rng: &mut SimRng, tx: &Transaction) -> u64 {
    ((tx.payer.balance_cents as f64) * rng.random_range(0.6..1.0)).max(100.0) as u64
}

fn other_city(world: &World, customer: usize, rng: &mut SimRng) -> usize {
    let home = world.customers[customer].home;
    loop {
        let city = rng.random_range(0..HOME_CITIES.len());
        if city != home {
            return city;
        }
    }
}

// ---------------------------------------------------------------- fraud

/// Credentials stolen; fraudster logs in from their own device elsewhere.
fn account_takeover(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    tx.session.key_input = pick(rng, &[(KeyInput::Pasted, 70), (KeyInput::Typed, 30)]);
    if signal(rng) {
        tx.device.id = world.fraud_devices.choose(rng).unwrap().clone();
        tx.device.platform = Platform::Android;
        tx.device.is_emulator = rng.random_bool(0.4);
        tx.device.is_rooted = rng.random_bool(0.5);
    }
    if signal(rng) {
        tx.device.geo = away_from_home(world, c, rng);
        tx.network.ip = brazilian_ip(rng);
    }
    if signal(rng) {
        tx.payer.password_changed_at = Some(at - Duration::minutes(rng.random_range(3..180)));
    }
    if signal(rng) {
        tx.session.started_at = at - Duration::seconds(rng.random_range(5..40));
    }
    tx.network.is_vpn = rng.random_bool(0.3);
    tx.amount_cents = drain(rng, &tx);
    tx
}

/// Victim is persuaded (often elderly) to send money to a mule.
fn social_engineering(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    tx.device.on_call = signal(rng);
    tx.session.key_input = pick(rng, &[(KeyInput::Pasted, 50), (KeyInput::Typed, 50)]);
    if signal(rng) {
        tx.amount_cents = drain(rng, &tx);
    }
    tx
}

/// "Bank security" calls the victim and asks for a remote-access app.
fn fake_call_center(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    tx.device.on_call = signal(rng);
    tx.device.remote_access_active = signal(rng);
    tx.session.key_input = KeyInput::Pasted;
    if rng.random_bool(0.5) {
        tx.payer.limit_changed_at = Some(at - Duration::minutes(rng.random_range(2..60)));
    }
    if signal(rng) {
        tx.amount_cents = drain(rng, &tx);
    }
    tx
}

/// Fraudster ports the victim's number to a new SIM and resets access.
fn sim_swap(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    if signal(rng) {
        tx.device.sim_changed_at = Some(at - Duration::hours(rng.random_range(1..48)));
    }
    if signal(rng) {
        tx.device.id = world.fraud_devices.choose(rng).unwrap().clone();
    }
    if signal(rng) {
        tx.payer.password_changed_at = Some(at - Duration::minutes(rng.random_range(5..240)));
    }
    if rng.random_bool(0.6) {
        tx.payer.limit_changed_at = Some(at - Duration::minutes(rng.random_range(5..240)));
    }
    if signal(rng) {
        tx.device.geo = away_from_home(world, c, rng);
    }
    tx.amount_cents = drain(rng, &tx);
    tx
}

/// Victim pays a mule (fake sale, fake investment). Device and session look
/// normal: the signal is on the payee side and in fan-in across customers.
fn mule_account(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    tx.session.key_input = pick(
        rng,
        &[
            (KeyInput::Pasted, 50),
            (KeyInput::Qr, 30),
            (KeyInput::Typed, 20),
        ],
    );
    tx.amount_cents = (tx.amount_cents as f64 * rng.random_range(1.0..4.0)) as u64;
    tx
}

/// Many Pix in a few minutes to drain the account before anyone reacts.
fn burst(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Vec<Transaction> {
    let n = rng.random_range(4..11);
    let device = signal(rng).then(|| world.fraud_devices.choose(rng).unwrap().clone());
    let mut t = at;
    (0..n)
        .map(|_| {
            t += Duration::seconds(rng.random_range(10..90));
            let mut tx = normal(world, c, t, rng, ids);
            tx.payee = mule(world, rng);
            tx.session.key_input = KeyInput::Pasted;
            if let Some(id) = &device {
                tx.device.id = id.clone();
            }
            tx.amount_cents = (tx.payer.balance_cents / n as u64).max(100);
            tx
        })
        .collect()
}

/// Many small Pix to the same payee, each below a typical alert threshold.
fn structuring(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Vec<Transaction> {
    let n = rng.random_range(5..13);
    let payee = mule(world, rng);
    let mut t = at;
    (0..n)
        .map(|_| {
            t += Duration::minutes(rng.random_range(3..20));
            let mut tx = normal(world, c, t, rng, ids);
            tx.payee = payee.clone();
            tx.amount_cents = rng.random_range(80_000..99_900);
            tx
        })
        .collect()
}

/// A single amount far above the customer's usual.
fn amount_anomaly(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = mule(world, rng);
    let typical = world.customers[c].typical_amount_cents;
    tx.amount_cents = (typical * rng.random_range(8.0..30.0)) as u64;
    tx.payer.balance_cents = tx.payer.balance_cents.max(tx.amount_cents);
    tx
}

// ---------------------------------------------------------------- bait

/// Customer on a trip: far location, maybe a foreign IP, paying a known payee.
fn legit_travel(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    if rng.random_bool(0.5) {
        let city = ABROAD_CITIES.choose(rng).unwrap();
        tx.device.geo = jitter(rng, city.geo, 0.05);
        tx.network.ip = foreign_ip(rng);
        tx.network.ip_country = city.country.to_string();
    } else {
        tx.device.geo = away_from_home(world, c, rng);
    }
    tx.network.is_vpn = rng.random_bool(0.2);
    tx
}

/// Customer bought a new phone (and maybe a new SIM). The new device persists.
fn legit_new_device(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let customer = &mut world.customers[c];
    customer.device_id = format!("{}_n{}", customer.device_id, rng.random_range(0..1000));
    if rng.random_bool(0.4) {
        customer.sim_changed_at = Some(at - Duration::hours(rng.random_range(1..72)));
    }
    let mut tx = normal(world, c, at, rng, ids);
    tx.session.started_at = at - Duration::seconds(rng.random_range(15..60));
    tx
}

/// A big but honest payment: car, rent deposit, a business.
fn legit_high_amount(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    let typical = world.customers[c].typical_amount_cents;
    tx.amount_cents = (typical * rng.random_range(5.0..15.0)) as u64;
    tx.payer.balance_cents = tx.payer.balance_cents.max(tx.amount_cents * 2);
    if rng.random_bool(0.5) {
        tx.payee = new_legit_payee(world, c, rng);
    }
    tx
}

/// Honest Pix in the middle of the night (local time), now or at the next night.
fn legit_night(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    // Already night (22h-5h local)? Pay now. Otherwise, the next night window.
    let local = at.with_timezone(&brt());
    let night = if local.hour() >= 22 || local.hour() < 5 {
        at
    } else {
        let date = local.date_naive() + Duration::days(1);
        let time =
            NaiveTime::from_hms_opt(rng.random_range(0..5), rng.random_range(0..60), 0).unwrap();
        date.and_time(time)
            .and_local_timezone(brt())
            .unwrap()
            .with_timezone(&Utc)
    };
    normal(world, c, night, rng, ids)
}

/// First Pix to someone new, sometimes with a recently created key.
fn legit_new_payee(
    world: &mut World,
    c: usize,
    at: DateTime<Utc>,
    rng: &mut SimRng,
    ids: &mut Ids,
) -> Transaction {
    let mut tx = normal(world, c, at, rng, ids);
    tx.payee = new_legit_payee(world, c, rng);
    tx.session.key_input = pick(rng, &[(KeyInput::Pasted, 50), (KeyInput::Typed, 50)]);
    if rng.random_bool(0.4) {
        tx.payee.key_created_at = at - Duration::days(rng.random_range(0..7));
    }
    tx
}

/// A point in another Brazilian city.
fn away_from_home(world: &World, customer: usize, rng: &mut SimRng) -> crate::model::Geo {
    let city = other_city(world, customer, rng);
    jitter(rng, HOME_CITIES[city].geo, 0.05)
}
