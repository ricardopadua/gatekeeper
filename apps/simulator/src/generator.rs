//! Runs the simulated clock: schedules each customer's Pix over the period,
//! decides which events become fraud or bait, and returns labeled
//! transactions in chronological order.

use anyhow::{Result, ensure};
use chrono::{DateTime, Duration, NaiveTime, Utc};
use rand::seq::IndexedRandom;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson};

use crate::SimRng;
use crate::behavior::{Ids, brt};
use crate::model::{Label, Scenario, Transaction};
use crate::scenarios;
use crate::world::World;

#[derive(Debug, Clone)]
pub struct Config {
    pub customers: usize,
    pub days: u32,
    /// Share of events that are fraud attacks. Burst and structuring attacks
    /// emit several transactions, so the fraud share of transactions is higher.
    pub fraud_rate: f64,
    /// Share of events that are legitimate but suspicious-looking.
    pub bait_rate: f64,
    pub seed: u64,
    pub start: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub transaction: Transaction,
    pub label: Label,
}

pub fn generate(cfg: &Config) -> Result<Vec<Record>> {
    ensure!(cfg.customers > 0, "customers must be > 0");
    ensure!(
        (0.0..=1.0).contains(&cfg.fraud_rate),
        "fraud_rate must be in [0, 1]"
    );
    ensure!(
        (0.0..=1.0).contains(&cfg.bait_rate),
        "bait_rate must be in [0, 1]"
    );
    ensure!(
        cfg.fraud_rate + cfg.bait_rate <= 1.0,
        "fraud_rate + bait_rate must be <= 1"
    );

    let mut rng = SimRng::seed_from_u64(cfg.seed);
    let mut world = World::generate(&mut rng, cfg.customers, cfg.start);
    let mut ids = Ids::default();

    let mut records = Vec::new();
    for (customer, at) in schedule(&world, cfg, &mut rng) {
        let scenario = draw_scenario(&world, customer, at, cfg, &mut rng);
        for transaction in scenarios::build(&mut world, scenario, customer, at, &mut rng, &mut ids)
        {
            let label = Label {
                end_to_end_id: transaction.end_to_end_id.clone(),
                is_fraud: scenario.is_fraud(),
                scenario,
            };
            records.push(Record { transaction, label });
        }
    }

    records.sort_by_key(|r| r.transaction.created_at);
    Ok(records)
}

/// Poisson number of Pix per customer per day, mostly inside the customer's
/// active hours (local time), sorted chronologically.
fn schedule(world: &World, cfg: &Config, rng: &mut SimRng) -> Vec<(usize, DateTime<Utc>)> {
    let first_day = cfg.start.with_timezone(&brt()).date_naive();
    let mut events = Vec::new();

    for (i, c) in world.customers.iter().enumerate() {
        let per_day = Poisson::new(c.daily_rate).unwrap();
        for day in 0..cfg.days {
            let date = first_day + Duration::days(i64::from(day));
            for _ in 0..per_day.sample(rng) as u32 {
                let hour = if rng.random_bool(0.95) {
                    rng.random_range(c.active_hours.0..c.active_hours.1)
                } else {
                    rng.random_range(0..24)
                };
                let time =
                    NaiveTime::from_hms_opt(hour, rng.random_range(0..60), rng.random_range(0..60))
                        .unwrap();
                let local = date.and_time(time).and_local_timezone(brt()).unwrap();
                events.push((i, local.with_timezone(&Utc)));
            }
        }
    }

    events.sort_by_key(|&(i, at)| (at, i));
    events
}

fn draw_scenario(
    world: &World,
    customer: usize,
    at: DateTime<Utc>,
    cfg: &Config,
    rng: &mut SimRng,
) -> Scenario {
    let r: f64 = rng.random();
    if r < cfg.fraud_rate {
        // Elderly customers are the preferred target of social-engineering scams.
        let elderly = world.customers[customer].age_at(at) >= 60;
        let weight = |s: &Scenario| match s {
            Scenario::SocialEngineering | Scenario::FakeCallCenter if elderly => 4,
            _ => 1,
        };
        *Scenario::FRAUD.choose_weighted(rng, weight).unwrap()
    } else if r < cfg.fraud_rate + cfg.bait_rate {
        *Scenario::BAIT.choose(rng).unwrap()
    } else {
        Scenario::Legit
    }
}
