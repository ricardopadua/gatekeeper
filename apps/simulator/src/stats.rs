//! Live counters shown on screen: totals, per-scenario counts, throughput
//! per second and a feed of the latest transactions.

use std::collections::{BTreeMap, VecDeque};

use crate::generator::Record;
use crate::model::Scenario;

/// Seconds of throughput history kept for the chart.
pub const HISTORY_SECS: u64 = 120;
/// Transactions kept in the live feed.
pub const FEED_LEN: usize = 50;

#[derive(Debug, Clone, Copy, Default)]
pub struct Second {
    pub total: u32,
    pub fraud: u32,
    pub bait: u32,
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub total: u64,
    pub fraud: u64,
    pub bait: u64,
    pub by_scenario: BTreeMap<Scenario, u64>,
    /// Newest first.
    pub feed: VecDeque<Record>,
    /// (second since engine start, counts), oldest first.
    pub timeline: VecDeque<(u64, Second)>,
}

impl Stats {
    pub fn record(&mut self, record: &Record, second: u64) {
        let scenario = record.label.scenario;
        let bait = Scenario::BAIT.contains(&scenario);

        self.total += 1;
        self.fraud += u64::from(record.label.is_fraud);
        self.bait += u64::from(bait);
        *self.by_scenario.entry(scenario).or_default() += 1;

        self.feed.push_front(record.clone());
        self.feed.truncate(FEED_LEN);

        if self.timeline.back().is_none_or(|(s, _)| *s < second) {
            self.timeline.push_back((second, Second::default()));
        }
        let slot = &mut self.timeline.back_mut().unwrap().1;
        slot.total += 1;
        slot.fraud += u32::from(record.label.is_fraud);
        slot.bait += u32::from(bait);
        while self
            .timeline
            .front()
            .is_some_and(|(s, _)| *s + HISTORY_SECS < second)
        {
            self.timeline.pop_front();
        }
    }

    /// Transactions per second over the last `window` complete seconds.
    pub fn tps(&self, now_second: u64, window: u64) -> f64 {
        let from = now_second.saturating_sub(window);
        let n: u32 = self
            .timeline
            .iter()
            .filter(|(s, _)| *s >= from && *s < now_second)
            .map(|(_, c)| c.total)
            .sum();
        f64::from(n) / window as f64
    }
}
