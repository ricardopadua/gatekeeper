//! Live mode: N customers acting concurrently in real time, organized in
//! packs. Each customer is a tokio task that waits a random interval, builds
//! a Pix (normal, fraud or bait, per the pack mix) and emits it to the sink.
//!
//! Timestamps come from a simulated clock that can run faster than real time
//! (`speed`), so a 1-minute pack can cover hours of simulated traffic.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rand::SeedableRng;
use rand_distr::{Distribution, Exp};
use serde::{Deserialize, Serialize};
use tokio::runtime::Runtime;
use tokio::task::JoinSet;

use crate::SimRng;
use crate::behavior::Ids;
use crate::export::{LABELS_FILE, TRANSACTIONS_FILE};
use crate::generator::Record;
use crate::mix::Mix;
use crate::model::Scenario;
use crate::scenarios;
use crate::stats::{HISTORY_SECS, Stats};
use crate::world::World;

// ---------------------------------------------------------------- clock

/// Simulated time = start + wall elapsed × speed.
pub struct Clock {
    wall_start: Instant,
    sim_start: DateTime<Utc>,
    speed: f64,
}

impl Clock {
    pub fn new(sim_start: DateTime<Utc>, speed: f64) -> Clock {
        Clock {
            wall_start: Instant::now(),
            sim_start,
            speed,
        }
    }

    pub fn now(&self) -> DateTime<Utc> {
        let sim = self.wall_start.elapsed().mul_f64(self.speed);
        self.sim_start + chrono::Duration::from_std(sim).unwrap_or_default()
    }

    /// Wall-clock instant at which simulated time reaches `t`.
    pub fn wall_at(&self, t: DateTime<Utc>) -> Instant {
        let sim = (t - self.sim_start).to_std().unwrap_or_default();
        self.wall_start + sim.div_f64(self.speed)
    }

    /// Whole wall seconds since the engine started.
    pub fn second(&self) -> u64 {
        self.wall_start.elapsed().as_secs()
    }
}

// ---------------------------------------------------------------- packs

/// A block of traffic: how many customers act at once, how often, for how
/// long, and what mix of legit, fraud and bait they produce.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pack {
    pub name: String,
    /// Customers acting concurrently (sampled from the world).
    pub customers: usize,
    /// Mean wall seconds between two Pix of the same customer.
    pub mean_interval_secs: f64,
    /// Wall seconds the pack runs.
    pub duration_secs: u64,
    /// When fired, start again every N wall seconds (from the previous start).
    pub repeat_every_secs: Option<u64>,
    pub mix: Mix,
}

impl Pack {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.customers > 0, "pack needs at least one customer");
        ensure!(self.mean_interval_secs > 0.0, "interval must be > 0");
        ensure!(self.duration_secs > 0, "duration must be > 0");
        if let Some(every) = self.repeat_every_secs {
            ensure!(
                every >= self.duration_secs,
                "repeat interval must be >= duration"
            );
        }
        self.mix.validate()
    }

    pub fn defaults() -> Vec<Pack> {
        vec![
            Pack {
                name: "Normal traffic".into(),
                customers: 100,
                mean_interval_secs: 5.0,
                duration_secs: 120,
                repeat_every_secs: None,
                mix: Mix::all(0.01, 0.0),
            },
            Pack {
                name: "False-positive bait".into(),
                customers: 100,
                mean_interval_secs: 5.0,
                duration_secs: 60,
                repeat_every_secs: None,
                mix: Mix::all(0.0, 1.0),
            },
            Pack {
                name: "Attack".into(),
                customers: 50,
                mean_interval_secs: 5.0,
                duration_secs: 60,
                repeat_every_secs: None,
                mix: Mix {
                    fraud_rate: 1.0,
                    bait_rate: 0.0,
                    fraud: vec![
                        Scenario::FakeCallCenter,
                        Scenario::MuleAccount,
                        Scenario::AccountTakeover,
                    ],
                    bait: Vec::new(),
                },
            },
            Pack {
                name: "Stress".into(),
                customers: 2_000,
                mean_interval_secs: 1.0,
                duration_secs: 60,
                repeat_every_secs: None,
                mix: Mix::all(0.01, 0.02),
            },
        ]
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct PackFile {
    pub packs: Vec<Pack>,
}

impl PackFile {
    pub fn load(path: &Path) -> Result<PackFile> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let file: PackFile =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        for pack in &file.packs {
            pack.validate()
                .with_context(|| format!("pack '{}'", pack.name))?;
        }
        Ok(file)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, toml::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", path.display()))
    }
}

// ---------------------------------------------------------------- engine

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Customers in the world; packs sample from them, so history carries over.
    pub pool: usize,
    pub seed: u64,
    /// Simulated seconds per wall second.
    pub speed: f64,
    /// Dry-run output: transactions.jsonl and labels.jsonl are appended here.
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RunStatus {
    Running(String),
    Waiting { next_in_secs: u64 },
    Done,
    Stopped,
}

#[derive(Debug, Clone)]
pub struct RunInfo {
    pub id: u64,
    pub name: String,
    pub status: RunStatus,
}

/// Everything the screen needs, copied out of the engine.
pub struct Snapshot {
    pub stats: Stats,
    pub active_customers: usize,
    pub runs: Vec<RunInfo>,
    /// Pack passes that are running or ended within the chart history.
    pub segments: Vec<Segment>,
    pub second: u64,
    pub sim_now: DateTime<Utc>,
}

/// One pass of a pack, in engine seconds. Drawn as a band on the chart.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub run_id: u64,
    pub pack: String,
    pub start: u64,
    pub end: Option<u64>,
    pub duration_secs: u64,
}

impl Segment {
    /// Share of the pass already elapsed, in [0, 1].
    pub fn progress(&self, now: u64) -> f32 {
        let elapsed = self.end.unwrap_or(now).saturating_sub(self.start);
        (elapsed as f32 / self.duration_secs.max(1) as f32).min(1.0)
    }
}

struct Run {
    info: RunInfo,
    cancel: Arc<AtomicBool>,
}

struct Shared {
    cfg: EngineConfig,
    clock: Clock,
    world: Mutex<(World, Ids, SimRng)>,
    stats: Mutex<Stats>,
    sink: Mutex<DryRunSink>,
    active: AtomicUsize,
    runs: Mutex<Vec<Run>>,
    segments: Mutex<Vec<Segment>>,
    next_run: AtomicU64,
}

pub struct Engine {
    shared: Arc<Shared>,
    rt: Runtime,
}

impl Engine {
    pub fn start(cfg: EngineConfig) -> Result<Engine> {
        ensure!(cfg.pool > 0, "world needs at least one customer");
        ensure!(cfg.speed > 0.0, "speed must be > 0");

        let clock = Clock::new(Utc::now(), cfg.speed);
        let mut rng = SimRng::seed_from_u64(cfg.seed);
        let world = World::generate(&mut rng, cfg.pool, clock.now());
        let sink = DryRunSink::open(&cfg.out_dir)?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_time()
            .build()?;

        let shared = Arc::new(Shared {
            cfg,
            clock,
            world: Mutex::new((world, Ids::default(), rng)),
            stats: Mutex::new(Stats::default()),
            sink: Mutex::new(sink),
            active: AtomicUsize::new(0),
            runs: Mutex::new(Vec::new()),
            segments: Mutex::new(Vec::new()),
            next_run: AtomicU64::new(1),
        });

        let flusher = Arc::clone(&shared);
        rt.spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let _ = flusher.sink.lock().unwrap().flush();
            }
        });

        Ok(Engine { shared, rt })
    }

    pub fn config(&self) -> &EngineConfig {
        &self.shared.cfg
    }

    /// Runs a pack now, alongside anything already running. Repeats if the
    /// pack has `repeat_every_secs`.
    pub fn fire(&self, pack: Pack) -> Result<u64> {
        pack.validate()?;
        let (id, cancel) = self.register(&pack.name);
        let shared = Arc::clone(&self.shared);
        self.rt.spawn(async move {
            loop {
                let started = Instant::now();
                shared.set_status(id, RunStatus::Running(pack.name.clone()));
                run_pack(&shared, &pack, id, &cancel).await;
                let Some(every) = pack.repeat_every_secs else {
                    break;
                };
                let next = started + Duration::from_secs(every);
                shared.set_status(
                    id,
                    RunStatus::Waiting {
                        next_in_secs: every,
                    },
                );
                if !sleep_until(next, None, &cancel).await {
                    break;
                }
            }
            shared.finish(id, &cancel);
        });
        Ok(id)
    }

    /// Runs packs one after another, optionally looping forever.
    pub fn run_queue(&self, packs: Vec<Pack>, looping: bool) -> Result<u64> {
        ensure!(!packs.is_empty(), "queue is empty");
        for pack in &packs {
            pack.validate()
                .with_context(|| format!("pack '{}'", pack.name))?;
        }
        let (id, cancel) = self.register("Queue");
        let shared = Arc::clone(&self.shared);
        self.rt.spawn(async move {
            'outer: loop {
                for (i, pack) in packs.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    let detail = format!("{} ({}/{})", pack.name, i + 1, packs.len());
                    shared.set_status(id, RunStatus::Running(detail));
                    run_pack(&shared, pack, id, &cancel).await;
                }
                if !looping {
                    break;
                }
            }
            shared.finish(id, &cancel);
        });
        Ok(id)
    }

    pub fn stop(&self, id: u64) {
        if let Some(run) = self
            .shared
            .runs
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.info.id == id)
        {
            run.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn stop_all(&self) {
        for run in self.shared.runs.lock().unwrap().iter() {
            run.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            stats: self.shared.stats.lock().unwrap().clone(),
            active_customers: self.shared.active.load(Ordering::Relaxed),
            runs: self
                .shared
                .runs
                .lock()
                .unwrap()
                .iter()
                .map(|r| r.info.clone())
                .collect(),
            segments: {
                let now = self.shared.clock.second();
                let mut segments = self.shared.segments.lock().unwrap();
                segments.retain(|s| s.end.is_none_or(|end| end + HISTORY_SECS >= now));
                segments.clone()
            },
            second: self.shared.clock.second(),
            sim_now: self.shared.clock.now(),
        }
    }

    fn register(&self, name: &str) -> (u64, Arc<AtomicBool>) {
        let id = self.shared.next_run.fetch_add(1, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        let info = RunInfo {
            id,
            name: name.to_string(),
            status: RunStatus::Running(name.to_string()),
        };
        self.shared.runs.lock().unwrap().push(Run {
            info,
            cancel: Arc::clone(&cancel),
        });
        (id, cancel)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop_all();
        let _ = self.shared.sink.lock().unwrap().flush();
    }
}

impl Shared {
    fn set_status(&self, id: u64, status: RunStatus) {
        if let Some(run) = self
            .runs
            .lock()
            .unwrap()
            .iter_mut()
            .find(|r| r.info.id == id)
        {
            run.info.status = status;
        }
    }

    fn finish(&self, id: u64, cancel: &AtomicBool) {
        let status = if cancel.load(Ordering::Relaxed) {
            RunStatus::Stopped
        } else {
            RunStatus::Done
        };
        self.set_status(id, status);
    }

    fn emit(&self, record: &Record) {
        if let Err(e) = self.sink.lock().unwrap().write(record) {
            eprintln!("sink error: {e:#}");
        }
        self.stats
            .lock()
            .unwrap()
            .record(record, self.clock.second());
    }
}

/// One pass of a pack: sample customers, run each as a task until the
/// pack's duration ends or it is cancelled.
async fn run_pack(shared: &Arc<Shared>, pack: &Pack, run_id: u64, cancel: &Arc<AtomicBool>) {
    let customers = {
        let (world, _, rng) = &mut *shared.world.lock().unwrap();
        let n = pack.customers.min(world.customers.len());
        rand::seq::index::sample(rng, world.customers.len(), n).into_vec()
    };
    let deadline = Instant::now() + Duration::from_secs(pack.duration_secs);
    shared.segments.lock().unwrap().push(Segment {
        run_id,
        pack: pack.name.clone(),
        start: shared.clock.second(),
        end: None,
        duration_secs: pack.duration_secs,
    });

    let mut tasks = JoinSet::new();
    for customer in customers {
        let shared = Arc::clone(shared);
        let cancel = Arc::clone(cancel);
        let mix = pack.mix.clone();
        let interval = Exp::new(1.0 / pack.mean_interval_secs).unwrap();
        let seed = shared.cfg.seed
            ^ (run_id << 40)
            ^ (customer as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        tasks.spawn(async move {
            let mut rng = SimRng::seed_from_u64(seed);
            shared.active.fetch_add(1, Ordering::Relaxed);
            'life: loop {
                let wait = Duration::from_secs_f64(interval.sample(&mut rng));
                if !sleep_until(Instant::now() + wait, Some(deadline), &cancel).await {
                    break;
                }
                let at = shared.clock.now();
                let (scenario, txs) = {
                    let (world, ids, _) = &mut *shared.world.lock().unwrap();
                    let scenario = mix.draw(world, customer, at, &mut rng);
                    (
                        scenario,
                        scenarios::build(world, scenario, customer, at, &mut rng, ids),
                    )
                };
                // Multi-step scenarios (burst, structuring, next-night bait)
                // are released when the simulated clock reaches each one.
                for tx in txs {
                    let when = shared.clock.wall_at(tx.created_at);
                    if !sleep_until(when, Some(deadline), &cancel).await {
                        break 'life;
                    }
                    shared.emit(&Record::new(tx, scenario));
                }
            }
            shared.active.fetch_sub(1, Ordering::Relaxed);
        });
    }
    while tasks.join_next().await.is_some() {}

    // A run has at most one open pass at a time.
    let end = shared.clock.second();
    if let Some(s) = shared
        .segments
        .lock()
        .unwrap()
        .iter_mut()
        .find(|s| s.run_id == run_id && s.end.is_none())
    {
        s.end = Some(end);
    }
}

/// Sleeps until `target`. Returns false if cancelled or if `deadline` comes first.
async fn sleep_until(target: Instant, deadline: Option<Instant>, cancel: &AtomicBool) -> bool {
    loop {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        let now = Instant::now();
        if now >= target {
            return true;
        }
        if deadline.is_some_and(|d| now >= d) {
            return false;
        }
        let until = deadline.map_or(target, |d| d.min(target));
        let step = until
            .saturating_duration_since(now)
            .min(Duration::from_millis(200));
        tokio::time::sleep(step.max(Duration::from_millis(1))).await;
    }
}

// ---------------------------------------------------------------- sink

/// Appends every emitted record to JSONL files (no gate needed).
struct DryRunSink {
    transactions: BufWriter<File>,
    labels: BufWriter<File>,
}

impl DryRunSink {
    fn open(dir: &Path) -> Result<DryRunSink> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let open = |name: &str| -> Result<BufWriter<File>> {
            let path = dir.join(name);
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("opening {}", path.display()))?;
            Ok(BufWriter::new(file))
        };
        Ok(DryRunSink {
            transactions: open(TRANSACTIONS_FILE)?,
            labels: open(LABELS_FILE)?,
        })
    }

    fn write(&mut self, record: &Record) -> Result<()> {
        serde_json::to_writer(&mut self.transactions, &record.transaction)?;
        self.transactions.write_all(b"\n")?;
        serde_json::to_writer(&mut self.labels, &record.label)?;
        self.labels.write_all(b"\n")?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.transactions.flush()?;
        self.labels.flush()?;
        Ok(())
    }
}
