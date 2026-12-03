//! Contract and determinism tests: everything the simulator emits must match
//! `schemas/`, and the same seed must always produce the same output.

use std::collections::HashSet;
use std::path::PathBuf;

use chrono::{TimeZone, Utc};
use gk_simulator::generator::{Config, Record, generate};
use gk_simulator::model::Scenario;
use jsonschema::{Registry, Validator};
use serde_json::Value;

fn schema(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../schemas")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn validators() -> (Validator, Validator) {
    let tx = schema("pix-transaction.schema.json");
    let label = schema("pix-label.schema.json");
    let registry = Registry::new()
        .add(tx["$id"].as_str().unwrap(), tx.clone())
        .unwrap()
        .prepare()
        .unwrap();
    let build = |s: &Value| {
        jsonschema::options()
            .with_registry(&registry)
            .should_validate_formats(true)
            .build(s)
            .unwrap()
    };
    (build(&tx), build(&label))
}

/// High fraud and bait rates so every scenario shows up in a small run.
fn config(seed: u64) -> Config {
    Config {
        customers: 200,
        days: 5,
        fraud_rate: 0.25,
        bait_rate: 0.25,
        seed,
        start: Utc.with_ymd_and_hms(2026, 11, 1, 3, 0, 0).unwrap(),
    }
}

fn to_json(records: &[Record]) -> Vec<String> {
    records
        .iter()
        .map(|r| serde_json::to_string(&(&r.transaction, &r.label)).unwrap())
        .collect()
}

#[test]
fn every_transaction_and_label_matches_the_schemas() {
    let (tx_validator, label_validator) = validators();
    let records = generate(&config(7)).unwrap();
    assert!(!records.is_empty());

    for r in &records {
        let tx = serde_json::to_value(&r.transaction).unwrap();
        let label = serde_json::to_value(&r.label).unwrap();
        let errors: Vec<String> = tx_validator
            .iter_errors(&tx)
            .chain(label_validator.iter_errors(&label))
            .map(|e| format!("{} at {}", e, e.instance_path()))
            .collect();
        assert!(errors.is_empty(), "{:?}: {errors:#?}", r.label.scenario);
    }
}

#[test]
fn every_scenario_is_generated() {
    let records = generate(&config(7)).unwrap();
    let seen: HashSet<Scenario> = records.iter().map(|r| r.label.scenario).collect();
    for scenario in std::iter::once(Scenario::Legit)
        .chain(Scenario::FRAUD)
        .chain(Scenario::BAIT)
    {
        assert!(seen.contains(&scenario), "{scenario:?} never generated");
    }
}

#[test]
fn labels_match_transactions() {
    let records = generate(&config(7)).unwrap();
    let mut ids = HashSet::new();
    for r in &records {
        assert_eq!(r.transaction.end_to_end_id, r.label.end_to_end_id);
        assert_eq!(r.label.is_fraud, r.label.scenario.is_fraud());
        assert!(
            ids.insert(r.label.end_to_end_id.clone()),
            "duplicate E2E ID"
        );
    }
}

#[test]
fn output_is_chronological() {
    let records = generate(&config(7)).unwrap();
    assert!(
        records
            .windows(2)
            .all(|w| w[0].transaction.created_at <= w[1].transaction.created_at)
    );
}

#[test]
fn same_seed_same_output_different_seed_different_output() {
    let a = to_json(&generate(&config(1)).unwrap());
    let b = to_json(&generate(&config(1)).unwrap());
    let c = to_json(&generate(&config(2)).unwrap());
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn rejects_invalid_rates() {
    let mut cfg = config(1);
    cfg.fraud_rate = 0.7;
    cfg.bait_rate = 0.5;
    assert!(generate(&cfg).is_err());
}
