//! The simulated world: customers (payers), legitimate payees, mule accounts
//! and a pool of devices owned by fraudsters. Everything is derived from the
//! seeded RNG, so the same seed always produces the same world.

use chrono::{DateTime, Duration, NaiveDate, Utc};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::SimRng;
use crate::model::{Geo, KeyType, Payee, PersonType, Platform};

/// ISPB of the bank running the gate (the payer's bank).
pub const OUR_ISPB: &str = "99999999";

/// ISPBs of other banks where payees hold accounts.
const OTHER_ISPBS: [&str; 6] = [
    "00000000", "60701190", "00360305", "18236120", "08561701", "31872495",
];

pub struct City {
    pub name: &'static str,
    pub geo: Geo,
    pub country: &'static str,
}

const fn city(name: &'static str, lat: f64, lon: f64, country: &'static str) -> City {
    City {
        name,
        geo: Geo { lat, lon },
        country,
    }
}

pub const HOME_CITIES: [City; 10] = [
    city("Fortaleza", -3.7319, -38.5267, "BR"),
    city("Sao Paulo", -23.5505, -46.6333, "BR"),
    city("Rio de Janeiro", -22.9068, -43.1729, "BR"),
    city("Belo Horizonte", -19.9167, -43.9345, "BR"),
    city("Recife", -8.0476, -34.8770, "BR"),
    city("Salvador", -12.9777, -38.5016, "BR"),
    city("Porto Alegre", -30.0346, -51.2177, "BR"),
    city("Curitiba", -25.4284, -49.2733, "BR"),
    city("Manaus", -3.1190, -60.0217, "BR"),
    city("Brasilia", -15.7939, -47.8828, "BR"),
];

pub const ABROAD_CITIES: [City; 4] = [
    city("Lisbon", 38.7223, -9.1393, "PT"),
    city("Miami", 25.7617, -80.1918, "US"),
    city("Buenos Aires", -34.6037, -58.3816, "AR"),
    city("Paris", 48.8566, 2.3522, "FR"),
];

/// A customer of our bank: static account data plus the behavior profile
/// that makes their normal traffic predictable.
pub struct Customer {
    pub document: String,
    pub account_id: String,
    pub account_opened_at: NaiveDate,
    pub birth_date: NaiveDate,
    pub password_changed_at: Option<DateTime<Utc>>,
    pub limit_changed_at: Option<DateTime<Utc>>,
    pub device_id: String,
    pub platform: Platform,
    pub sim_changed_at: Option<DateTime<Utc>>,
    pub home: usize,
    pub ip: String,
    /// Typical balance; each transaction draws around it.
    pub balance_cents: u64,
    /// Median Pix amount for this customer.
    pub typical_amount_cents: f64,
    /// Average Pix per day.
    pub daily_rate: f64,
    /// Local (BRT) hours in which the customer is usually active: [start, end).
    pub active_hours: (u32, u32),
    /// Indices into `World::payees` the customer pays often.
    pub frequent_payees: Vec<usize>,
}

impl Customer {
    pub fn age_at(&self, at: DateTime<Utc>) -> i32 {
        at.date_naive().years_since(self.birth_date).unwrap_or(0) as i32
    }
}

pub struct World {
    pub start: DateTime<Utc>,
    pub customers: Vec<Customer>,
    /// Legitimate people and businesses.
    pub payees: Vec<Payee>,
    /// Accounts controlled by fraudsters: new account, new key, many payers.
    pub mules: Vec<Payee>,
    /// Devices used by fraudsters; shared across victims ("device of another CPF").
    pub fraud_devices: Vec<String>,
}

impl World {
    pub fn generate(rng: &mut SimRng, customers: usize, start: DateTime<Utc>) -> World {
        let payees: Vec<Payee> = (0..(customers * 2).max(20))
            .map(|i| legit_payee(rng, i, start))
            .collect();
        let mules: Vec<Payee> = (0..(customers / 50).max(5))
            .map(|i| mule_payee(rng, i, start))
            .collect();
        let fraud_devices = (0..(customers / 100).max(3))
            .map(|i| format!("dev_fraud_{i:04}"))
            .collect();
        let customers = (0..customers)
            .map(|i| customer(rng, i, start, payees.len()))
            .collect();

        World {
            start,
            customers,
            payees,
            mules,
            fraud_devices,
        }
    }
}

fn customer(rng: &mut SimRng, i: usize, start: DateTime<Utc>, n_payees: usize) -> Customer {
    let age_years = rng.random_range(18..85);
    let birth_date =
        start.date_naive() - Duration::days(age_years * 365 + rng.random_range(0..365));
    let account_opened_at = start.date_naive() - Duration::days(rng.random_range(30..3650));
    let typical_amount_cents = rng.random_range(2_000.0..60_000.0);
    let active_start = rng.random_range(6..11);

    Customer {
        document: digits(rng, 11),
        account_id: format!("acc_{i:06}"),
        account_opened_at,
        birth_date,
        password_changed_at: rng
            .random_bool(0.6)
            .then(|| start - Duration::days(rng.random_range(60..900))),
        limit_changed_at: rng
            .random_bool(0.3)
            .then(|| start - Duration::days(rng.random_range(60..900))),
        device_id: format!("dev_{i:06}"),
        platform: *[
            Platform::Android,
            Platform::Android,
            Platform::Ios,
            Platform::Web,
        ]
        .choose(rng)
        .unwrap(),
        sim_changed_at: rng
            .random_bool(0.4)
            .then(|| start - Duration::days(rng.random_range(90..1500))),
        home: rng.random_range(0..HOME_CITIES.len()),
        ip: brazilian_ip(rng),
        balance_cents: (typical_amount_cents * rng.random_range(5.0..40.0)) as u64,
        typical_amount_cents,
        daily_rate: rng.random_range(0.3..4.0),
        active_hours: (active_start, rng.random_range(18..23)),
        frequent_payees: (0..rng.random_range(2..8))
            .map(|_| rng.random_range(0..n_payees))
            .collect(),
    }
}

fn legit_payee(rng: &mut SimRng, i: usize, start: DateTime<Utc>) -> Payee {
    let legal = rng.random_bool(0.2);
    let document = digits(rng, if legal { 14 } else { 11 });
    let (key, key_type) = pix_key(rng, &document, legal, i);
    // Noise: some honest payees have just opened their account and key.
    let new = rng.random_bool(0.10);
    let (key_days, account_days) = if new {
        (0..30, 0..60)
    } else {
        (180..1800, 365..5000)
    };

    Payee {
        key,
        key_type,
        key_created_at: start - Duration::days(rng.random_range(key_days)),
        document,
        person_type: if legal {
            PersonType::Legal
        } else {
            PersonType::Natural
        },
        ispb: OTHER_ISPBS.choose(rng).unwrap().to_string(),
        account_opened_at: start.date_naive() - Duration::days(rng.random_range(account_days)),
        // Noise: a few honest payees carry an old, unrelated fraud mark.
        fraud_marks: u32::from(rng.random_bool(0.01)),
    }
}

fn mule_payee(rng: &mut SimRng, i: usize, start: DateTime<Utc>) -> Payee {
    let legal = rng.random_bool(0.15);
    let document = digits(rng, if legal { 14 } else { 11 });
    let (key, key_type) = pix_key(rng, &document, legal, 900_000 + i);
    // Many mules are old accounts rented from real people: age alone
    // must not give them away.
    let rented = rng.random_bool(0.4);
    let (key_hours, account_days) = if rented {
        (24 * 30..24 * 900, 365..4000)
    } else {
        (1..24 * 15, 0..45)
    };

    Payee {
        key,
        key_type,
        key_created_at: start - Duration::hours(rng.random_range(key_hours)),
        document,
        person_type: if legal {
            PersonType::Legal
        } else {
            PersonType::Natural
        },
        ispb: OTHER_ISPBS.choose(rng).unwrap().to_string(),
        account_opened_at: start.date_naive() - Duration::days(rng.random_range(account_days)),
        // Some mules are still clean in DICT: they must be caught by behavior.
        fraud_marks: if rented {
            rng.random_range(0..2)
        } else {
            rng.random_range(0..4)
        },
    }
}

fn pix_key(rng: &mut SimRng, document: &str, legal: bool, i: usize) -> (String, KeyType) {
    match rng.random_range(0..4) {
        0 if legal => (document.to_string(), KeyType::Cnpj),
        0 => (document.to_string(), KeyType::Cpf),
        1 => (format!("+5585{}", digits(rng, 9)), KeyType::Phone),
        2 => (format!("payee{i}@example.com"), KeyType::Email),
        _ => (evp(rng), KeyType::Evp),
    }
}

/// Random key (EVP): a UUID v4-shaped string.
fn evp(rng: &mut SimRng) -> String {
    let hex = |rng: &mut SimRng, n: usize| -> String {
        (0..n)
            .map(|_| char::from_digit(rng.random_range(0..16), 16).unwrap())
            .collect()
    };
    format!(
        "{}-{}-4{}-a{}-{}",
        hex(rng, 8),
        hex(rng, 4),
        hex(rng, 3),
        hex(rng, 3),
        hex(rng, 12)
    )
}

pub fn digits(rng: &mut SimRng, n: usize) -> String {
    (0..n)
        .map(|_| char::from(b'0' + rng.random_range(0..10u8)))
        .collect()
}

pub fn brazilian_ip(rng: &mut SimRng) -> String {
    let first = *[177u8, 179, 186, 187, 189, 191, 200, 201]
        .choose(rng)
        .unwrap();
    format!(
        "{first}.{}.{}.{}",
        rng.random_range(0..256),
        rng.random_range(0..256),
        rng.random_range(1..255)
    )
}

pub fn foreign_ip(rng: &mut SimRng) -> String {
    format!(
        "{}.{}.{}.{}",
        rng.random_range(2..100),
        rng.random_range(0..256),
        rng.random_range(0..256),
        rng.random_range(1..255)
    )
}

/// Small random offset (a few km) around a point.
pub fn jitter(rng: &mut SimRng, geo: Geo, degrees: f64) -> Geo {
    Geo {
        lat: (geo.lat + rng.random_range(-degrees..degrees)).clamp(-90.0, 90.0),
        lon: (geo.lon + rng.random_range(-degrees..degrees)).clamp(-180.0, 180.0),
    }
}
