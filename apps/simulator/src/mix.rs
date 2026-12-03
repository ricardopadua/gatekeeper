//! Traffic mix: what share of events is fraud or bait, and which scenarios
//! are enabled. Shared by the batch generator and live packs.

use anyhow::{Result, ensure};
use chrono::{DateTime, Utc};
use rand::RngExt;
use rand::seq::IndexedRandom;
use serde::{Deserialize, Serialize};

use crate::SimRng;
use crate::model::Scenario;
use crate::world::World;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mix {
    /// Share of events that are fraud attacks.
    pub fraud_rate: f64,
    /// Share of events that are legitimate but suspicious-looking.
    pub bait_rate: f64,
    /// Enabled fraud scenarios.
    pub fraud: Vec<Scenario>,
    /// Enabled bait scenarios.
    pub bait: Vec<Scenario>,
}

impl Mix {
    /// Every scenario enabled.
    pub fn all(fraud_rate: f64, bait_rate: f64) -> Mix {
        Mix {
            fraud_rate,
            bait_rate,
            fraud: Scenario::FRAUD.to_vec(),
            bait: Scenario::BAIT.to_vec(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.fraud_rate),
            "fraud rate must be in [0, 1]"
        );
        ensure!(
            (0.0..=1.0).contains(&self.bait_rate),
            "bait rate must be in [0, 1]"
        );
        ensure!(
            self.fraud_rate + self.bait_rate <= 1.0,
            "fraud rate + bait rate must be <= 1"
        );
        ensure!(
            self.fraud_rate == 0.0 || !self.fraud.is_empty(),
            "fraud rate > 0 needs at least one fraud scenario"
        );
        ensure!(
            self.bait_rate == 0.0 || !self.bait.is_empty(),
            "bait rate > 0 needs at least one bait scenario"
        );
        ensure!(
            self.fraud.iter().all(|s| s.is_fraud()),
            "fraud list has a non-fraud scenario"
        );
        ensure!(
            self.bait.iter().all(|s| Scenario::BAIT.contains(s)),
            "bait list has a non-bait scenario"
        );
        Ok(())
    }

    /// Decides what the next event of `customer` at `at` will be.
    pub fn draw(
        &self,
        world: &World,
        customer: usize,
        at: DateTime<Utc>,
        rng: &mut SimRng,
    ) -> Scenario {
        let r: f64 = rng.random();
        if r < self.fraud_rate {
            // Elderly customers are the preferred target of social-engineering scams.
            let elderly = world.customers[customer].age_at(at) >= 60;
            let weight = |s: &Scenario| match s {
                Scenario::SocialEngineering | Scenario::FakeCallCenter if elderly => 4,
                _ => 1,
            };
            *self.fraud.choose_weighted(rng, weight).unwrap()
        } else if r < self.fraud_rate + self.bait_rate {
            *self.bait.choose(rng).unwrap()
        } else {
            Scenario::Legit
        }
    }
}
