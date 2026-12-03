use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use clap::{Parser, Subcommand};

use gk_simulator::behavior::brt;
use gk_simulator::export::{LABELS_FILE, TRANSACTIONS_FILE, write_jsonl};
use gk_simulator::generator::{Config, generate};

#[derive(Parser)]
#[command(name = "gk-sim", version, about = "Gatekeeper Pix traffic simulator")]
struct Cli {
    /// Defaults to `gui`.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Open the control panel (packs, queue, live metrics).
    Gui,
    /// Generate a labeled dataset (dry-run, no gate needed).
    Export {
        #[arg(long, default_value_t = 1_000)]
        customers: usize,
        #[arg(long, default_value_t = 30)]
        days: u32,
        /// Share of events that are fraud attacks.
        #[arg(long, default_value_t = 0.01)]
        fraud_rate: f64,
        /// Share of events that are legitimate but suspicious-looking.
        #[arg(long, default_value_t = 0.02)]
        bait_rate: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// First simulated day (YYYY-MM-DD, Brasilia time).
        #[arg(long, default_value = "2026-11-01")]
        start: NaiveDate,
        #[arg(long, default_value = "data")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command.unwrap_or(Command::Gui) {
        Command::Gui => gk_simulator::gui::run().map_err(|e| anyhow::anyhow!("gui: {e}")),
        Command::Export {
            customers,
            days,
            fraud_rate,
            bait_rate,
            seed,
            start,
            out,
        } => {
            let cfg = Config {
                customers,
                days,
                fraud_rate,
                bait_rate,
                seed,
                start: start_of_day(start)?,
            };
            let records = generate(&cfg)?;
            write_jsonl(&records, &out)?;

            let mut by_scenario = BTreeMap::new();
            for r in &records {
                *by_scenario.entry(r.label.scenario).or_insert(0usize) += 1;
            }
            let fraud = records.iter().filter(|r| r.label.is_fraud).count();

            println!(
                "wrote {TRANSACTIONS_FILE} and {LABELS_FILE} to {}",
                out.display()
            );
            println!(
                "transactions: {}  fraud: {} ({:.2}%)",
                records.len(),
                fraud,
                100.0 * fraud as f64 / records.len().max(1) as f64
            );
            for (scenario, n) in by_scenario {
                println!(
                    "  {:<20} {n}",
                    serde_json::to_value(scenario)?.as_str().unwrap_or("?")
                );
            }
            Ok(())
        }
    }
}

fn start_of_day(date: NaiveDate) -> Result<DateTime<Utc>> {
    let local = date
        .and_hms_opt(0, 0, 0)
        .and_then(|t| t.and_local_timezone(brt()).single())
        .context("invalid start date")?;
    Ok(local.with_timezone(&Utc))
}
