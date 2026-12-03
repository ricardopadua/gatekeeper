//! Dry-run output: transactions and labels as two JSONL files, joined by
//! `end_to_end_id`. Kept apart so the label never travels with the payload.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

use crate::generator::Record;

pub const TRANSACTIONS_FILE: &str = "transactions.jsonl";
pub const LABELS_FILE: &str = "labels.jsonl";

pub fn write_jsonl(records: &[Record], out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;

    let mut transactions = writer(&out_dir.join(TRANSACTIONS_FILE))?;
    let mut labels = writer(&out_dir.join(LABELS_FILE))?;
    for record in records {
        serde_json::to_writer(&mut transactions, &record.transaction)?;
        transactions.write_all(b"\n")?;
        serde_json::to_writer(&mut labels, &record.label)?;
        labels.write_all(b"\n")?;
    }
    transactions.flush()?;
    labels.flush()?;
    Ok(())
}

fn writer(path: &Path) -> Result<BufWriter<File>> {
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    Ok(BufWriter::new(file))
}
