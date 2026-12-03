//! Live engine: packs run concurrent customers, respect their mix, write a
//! valid dry-run output and can be stopped.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use gk_simulator::live::{Engine, EngineConfig, Pack, PackFile, RunStatus};
use gk_simulator::mix::Mix;
use gk_simulator::model::Scenario;

fn out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gk-sim-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn engine(name: &str) -> Engine {
    Engine::start(EngineConfig {
        pool: 300,
        seed: 1,
        speed: 60.0,
        out_dir: out_dir(name),
    })
    .unwrap()
}

fn pack(mix: Mix) -> Pack {
    Pack {
        name: "test".into(),
        customers: 100,
        mean_interval_secs: 0.1,
        duration_secs: 2,
        repeat_every_secs: None,
        mix,
    }
}

fn wait_finished(engine: &Engine, id: u64) -> RunStatus {
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        let status = engine
            .snapshot()
            .runs
            .into_iter()
            .find(|r| r.id == id)
            .unwrap()
            .status;
        if matches!(status, RunStatus::Done | RunStatus::Stopped) || Instant::now() > until {
            return status;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn pack_emits_concurrent_traffic_and_writes_jsonl() {
    let engine = engine("emit");
    let id = engine.fire(pack(Mix::all(0.1, 0.1))).unwrap();
    assert_eq!(wait_finished(&engine, id), RunStatus::Done);

    let snap = engine.snapshot();
    assert!(
        snap.stats.total > 500,
        "only {} transactions",
        snap.stats.total
    );
    assert_eq!(snap.active_customers, 0);

    let dir = engine.config().out_dir.clone();
    drop(engine); // flushes the sink
    let lines = |f: &str| {
        std::fs::read_to_string(dir.join(f))
            .unwrap()
            .lines()
            .count() as u64
    };
    assert_eq!(lines("transactions.jsonl"), snap.stats.total);
    assert_eq!(lines("labels.jsonl"), snap.stats.total);
}

#[test]
fn fraud_only_pack_emits_only_enabled_fraud() {
    let engine = engine("fraud");
    let mix = Mix {
        fraud_rate: 1.0,
        bait_rate: 0.0,
        fraud: vec![Scenario::FakeCallCenter, Scenario::MuleAccount],
        bait: Vec::new(),
    };
    let id = engine.fire(pack(mix)).unwrap();
    wait_finished(&engine, id);

    let stats = engine.snapshot().stats;
    assert!(stats.total > 0);
    assert_eq!(stats.fraud, stats.total);
    assert!(
        stats
            .by_scenario
            .keys()
            .all(|s| matches!(s, Scenario::FakeCallCenter | Scenario::MuleAccount))
    );
}

#[test]
fn bait_only_pack_emits_no_fraud() {
    let engine = engine("bait");
    let id = engine.fire(pack(Mix::all(0.0, 1.0))).unwrap();
    wait_finished(&engine, id);

    let stats = engine.snapshot().stats;
    assert!(stats.total > 0);
    assert_eq!(stats.fraud, 0);
    assert_eq!(stats.bait, stats.total);
}

#[test]
fn stop_cancels_a_running_pack() {
    let engine = engine("stop");
    let mut long = pack(Mix::all(0.01, 0.0));
    long.duration_secs = 600;
    let id = engine.fire(long).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    engine.stop(id);
    assert_eq!(wait_finished(&engine, id), RunStatus::Stopped);
}

#[test]
fn queue_runs_packs_in_order() {
    let engine = engine("queue");
    let mut first = pack(Mix::all(0.0, 0.0));
    first.duration_secs = 1;
    let mut second = pack(Mix {
        fraud_rate: 1.0,
        ..Mix::all(1.0, 0.0)
    });
    second.duration_secs = 1;
    let id = engine.run_queue(vec![first, second], false).unwrap();
    assert_eq!(wait_finished(&engine, id), RunStatus::Done);

    let stats = engine.snapshot().stats;
    assert!(
        stats
            .by_scenario
            .get(&Scenario::Legit)
            .copied()
            .unwrap_or(0)
            > 0
    );
    assert!(stats.fraud > 0);
}

#[test]
fn invalid_packs_are_rejected() {
    let engine = engine("invalid");
    let mut bad = pack(Mix {
        fraud_rate: 0.5,
        fraud: Vec::new(),
        ..Mix::all(0.5, 0.0)
    });
    assert!(engine.fire(bad.clone()).is_err());
    bad.mix = Mix::all(0.0, 0.0);
    bad.customers = 0;
    assert!(engine.fire(bad).is_err());
}

#[test]
fn default_packs_round_trip_through_toml() {
    let path = out_dir("packs").with_extension("toml");
    let file = PackFile {
        packs: Pack::defaults(),
    };
    file.save(&path).unwrap();
    assert_eq!(PackFile::load(&path).unwrap().packs, Pack::defaults());
    let _ = std::fs::remove_file(path);
}
