//! Control panel: build packs, fire them or queue them, and watch the
//! traffic live. Dry-run until the gate exists.

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Legend, Line, Plot, PlotPoints};

use crate::behavior::brt;
use crate::generator::Record;
use crate::live::{Engine, EngineConfig, Pack, PackFile, RunStatus, Snapshot};
use crate::mix::Mix;
use crate::model::Scenario;
use crate::stats::HISTORY_SECS;

const FRAUD: Color32 = Color32::from_rgb(220, 70, 70);
const BAIT: Color32 = Color32::from_rgb(230, 150, 40);
const LEGIT: Color32 = Color32::from_rgb(70, 130, 220);

pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Gatekeeper · Pix simulator")
            .with_inner_size([1400.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native(
        "gk-sim",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}

struct App {
    // World settings, applied when the engine (re)starts.
    pool: usize,
    seed: u64,
    speed: f64,
    out_dir: String,
    engine: Option<Engine>,

    packs: Vec<Pack>,
    selected: usize,
    packs_file: String,
    queue: Vec<Pack>,
    queue_loop: bool,

    message: Option<(String, bool)>,
}

impl Default for App {
    fn default() -> Self {
        App {
            pool: 10_000,
            seed: 42,
            speed: 1.0,
            out_dir: "data/live".into(),
            engine: None,
            packs: Pack::defaults(),
            selected: 0,
            packs_file: "packs.toml".into(),
            queue: Vec::new(),
            queue_loop: false,
            message: None,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let snapshot = self.engine.as_ref().map(Engine::snapshot);

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui, snapshot.as_ref()));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("packs")
            .resizable(true)
            .default_size(380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.world_section(ui);
                    ui.separator();
                    self.packs_section(ui);
                    ui.separator();
                    self.pack_editor(ui);
                });
            });
        egui::Panel::right("runs")
            .resizable(true)
            .default_size(300.0)
            .show(ui, |ui| {
                self.queue_section(ui);
                ui.separator();
                self.runs_section(ui, snapshot.as_ref());
            });
        egui::CentralPanel::default().show(ui, |ui| match &snapshot {
            Some(s) => live_view(ui, s),
            None => {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Start the engine (left panel) to fire packs.").size(18.0),
                    );
                });
            }
        });

        ui.ctx().request_repaint_after(Duration::from_millis(250));
    }
}

impl App {
    fn notify(&mut self, text: impl Into<String>, error: bool) {
        self.message = Some((text.into(), error));
    }

    fn top_bar(&self, ui: &mut egui::Ui, snapshot: Option<&Snapshot>) {
        ui.horizontal(|ui| {
            ui.heading("Gatekeeper · Pix simulator");
            ui.separator();
            match snapshot {
                Some(s) => {
                    ui.label(RichText::new("● engine running").color(Color32::from_rgb(60, 170, 90)));
                    let sim = s.sim_now.with_timezone(&brt()).format("%d/%m %H:%M:%S");
                    ui.label(format!("simulated clock {sim} BRT"));
                }
                None => {
                    ui.label(RichText::new("● engine stopped").weak());
                }
            }
            ui.separator();
            ui.label(RichText::new("gate: dry-run (not connected)").weak())
                .on_hover_text("Transactions are written to JSONL. The confusion matrix appears once the gate answers.");
        });
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        match &self.message {
            Some((text, true)) => ui.label(RichText::new(text).color(FRAUD)),
            Some((text, false)) => ui.label(text),
            None => ui.label(RichText::new("ready").weak()),
        };
    }

    fn world_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("World");
        egui::Grid::new("world").num_columns(2).show(ui, |ui| {
            ui.label("Customers in world");
            ui.add(
                egui::DragValue::new(&mut self.pool)
                    .range(1..=1_000_000)
                    .speed(100),
            );
            ui.end_row();
            ui.label("Seed");
            ui.add(egui::DragValue::new(&mut self.seed));
            ui.end_row();
            ui.label("Clock speed");
            ui.add(
                egui::DragValue::new(&mut self.speed)
                    .range(0.1..=3600.0)
                    .suffix("×"),
            )
            .on_hover_text("Simulated seconds per real second. 60× = one hour per minute.");
            ui.end_row();
            ui.label("Output dir");
            ui.text_edit_singleline(&mut self.out_dir);
            ui.end_row();
        });

        ui.horizontal(|ui| {
            let label = if self.engine.is_some() {
                "Restart engine"
            } else {
                "Start engine"
            };
            if ui
                .button(label)
                .on_hover_text("Generates the world and resets the live counters.")
                .clicked()
            {
                self.engine = None; // stop and flush the previous one first
                let cfg = EngineConfig {
                    pool: self.pool,
                    seed: self.seed,
                    speed: self.speed,
                    out_dir: PathBuf::from(&self.out_dir),
                };
                match Engine::start(cfg) {
                    Ok(engine) => {
                        self.engine = Some(engine);
                        self.notify(
                            format!(
                                "engine started: {} customers, appending to {}",
                                self.pool, self.out_dir
                            ),
                            false,
                        );
                    }
                    Err(e) => self.notify(format!("{e:#}"), true),
                }
            }
            if self.engine.is_some() && ui.button("Stop engine").clicked() {
                self.engine = None;
                self.notify("engine stopped", false);
            }
        });
    }

    fn packs_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Packs");
        for (i, pack) in self.packs.iter().enumerate() {
            let text = format!(
                "{}  ·  {} customers · {}s",
                pack.name, pack.customers, pack.duration_secs
            );
            if ui.selectable_label(i == self.selected, text).clicked() {
                self.selected = i;
            }
        }
        ui.horizontal(|ui| {
            if ui.button("New").clicked() {
                self.packs.push(Pack {
                    name: "New pack".into(),
                    ..Pack::defaults()[0].clone()
                });
                self.selected = self.packs.len() - 1;
            }
            if ui.button("Duplicate").clicked() && !self.packs.is_empty() {
                let mut copy = self.packs[self.selected].clone();
                copy.name.push_str(" (copy)");
                self.packs.push(copy);
                self.selected = self.packs.len() - 1;
            }
            if ui.button("Delete").clicked() && self.packs.len() > 1 {
                self.packs.remove(self.selected);
                self.selected = self.selected.min(self.packs.len() - 1);
            }
        });
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut self.packs_file);
            if ui.button("Save").clicked() {
                let file = PackFile {
                    packs: self.packs.clone(),
                };
                match file.save(&PathBuf::from(&self.packs_file)) {
                    Ok(()) => self.notify(
                        format!("saved {} packs to {}", self.packs.len(), self.packs_file),
                        false,
                    ),
                    Err(e) => self.notify(format!("{e:#}"), true),
                }
            }
            if ui.button("Load").clicked() {
                match PackFile::load(&PathBuf::from(&self.packs_file)) {
                    Ok(file) if !file.packs.is_empty() => {
                        self.packs = file.packs;
                        self.selected = 0;
                        self.notify(format!("loaded {} packs", self.packs.len()), false);
                    }
                    Ok(_) => self.notify("file has no packs", true),
                    Err(e) => self.notify(format!("{e:#}"), true),
                }
            }
        });
    }

    fn pack_editor(&mut self, ui: &mut egui::Ui) {
        let Some(pack) = self.packs.get_mut(self.selected) else {
            return;
        };
        ui.heading("Edit pack");

        egui::Grid::new("pack").num_columns(2).show(ui, |ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut pack.name);
            ui.end_row();
            ui.label("Simultaneous customers");
            ui.add(
                egui::DragValue::new(&mut pack.customers)
                    .range(1..=100_000)
                    .speed(10),
            );
            ui.end_row();
            ui.label("Avg. interval per customer");
            ui.add(
                egui::DragValue::new(&mut pack.mean_interval_secs)
                    .range(0.05..=3600.0)
                    .speed(0.1)
                    .suffix(" s"),
            );
            ui.end_row();
            ui.label("Duration");
            ui.add(
                egui::DragValue::new(&mut pack.duration_secs)
                    .range(1..=86_400)
                    .suffix(" s"),
            );
            ui.end_row();
            ui.label("Repeat every");
            ui.horizontal(|ui| {
                let mut on = pack.repeat_every_secs.is_some();
                ui.checkbox(&mut on, "");
                let mut minutes = pack.repeat_every_secs.map_or(5, |s| s.div_ceil(60));
                ui.add_enabled(
                    on,
                    egui::DragValue::new(&mut minutes)
                        .range(1..=1440)
                        .suffix(" min"),
                );
                pack.repeat_every_secs = on.then_some(minutes * 60);
            });
            ui.end_row();
        });

        let expected = pack.customers as f64 / pack.mean_interval_secs;
        ui.label(RichText::new(format!("≈ {expected:.0} Pix/s while running")).weak());

        ui.add_space(6.0);
        ui.label(RichText::new("Mix").strong());
        mix_editor(ui, &mut pack.mix);

        let valid = pack.validate();
        if let Err(e) = &valid {
            ui.label(RichText::new(format!("{e:#}")).color(FRAUD));
        }

        let pack = pack.clone();
        let (mut fire, mut enqueue) = (false, false);
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let can_fire = valid.is_ok() && self.engine.is_some();
            fire = ui
                .add_enabled(
                    can_fire,
                    egui::Button::new(RichText::new("▶ Fire now").strong()),
                )
                .on_disabled_hover_text("Start the engine and fix the pack first")
                .clicked();
            enqueue = ui
                .add_enabled(valid.is_ok(), egui::Button::new("Add to queue"))
                .clicked();
        });

        if fire && let Some(engine) = &self.engine {
            match engine.fire(pack.clone()) {
                Ok(id) => self.notify(format!("fired '{}' (run #{id})", pack.name), false),
                Err(e) => self.notify(format!("{e:#}"), true),
            }
        }
        if enqueue {
            self.notify(format!("queued '{}'", pack.name), false);
            self.queue.push(pack);
        }
    }

    fn queue_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Queue");
        if self.queue.is_empty() {
            ui.label(
                RichText::new("Add packs with \"Add to queue\". They run one after another.")
                    .weak(),
            );
        }
        let mut action = None;
        for (i, pack) in self.queue.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{}. {} ({}s)",
                    i + 1,
                    pack.name,
                    pack.duration_secs
                ));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("✕").clicked() {
                        action = Some((i, 0));
                    }
                    if ui.small_button("↓").clicked() {
                        action = Some((i, 1));
                    }
                    if ui.small_button("↑").clicked() {
                        action = Some((i, -1));
                    }
                });
            });
        }
        match action {
            Some((i, 0)) => {
                self.queue.remove(i);
            }
            Some((i, 1)) if i + 1 < self.queue.len() => self.queue.swap(i, i + 1),
            Some((i, -1)) if i > 0 => self.queue.swap(i, i - 1),
            _ => {}
        }
        ui.checkbox(&mut self.queue_loop, "Loop queue");
        ui.horizontal(|ui| {
            let can_run = self.engine.is_some() && !self.queue.is_empty();
            if ui
                .add_enabled(can_run, egui::Button::new("▶ Run queue"))
                .clicked()
                && let Some(engine) = &self.engine
            {
                match engine.run_queue(self.queue.clone(), self.queue_loop) {
                    Ok(id) => self.notify(format!("queue started (run #{id})"), false),
                    Err(e) => self.notify(format!("{e:#}"), true),
                }
            }
            if ui.button("Clear").clicked() {
                self.queue.clear();
            }
        });
    }

    fn runs_section(&mut self, ui: &mut egui::Ui, snapshot: Option<&Snapshot>) {
        ui.heading("Runs");
        let Some(s) = snapshot else {
            ui.label(RichText::new("engine stopped").weak());
            return;
        };
        let Some(engine) = &self.engine else { return };
        if s.runs.is_empty() {
            ui.label(RichText::new("nothing fired yet").weak());
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            for run in s.runs.iter().rev() {
                ui.horizontal(|ui| {
                    let (text, color) = match &run.status {
                        RunStatus::Running(detail) => (
                            format!("running · {detail}"),
                            Color32::from_rgb(60, 170, 90),
                        ),
                        RunStatus::Waiting { next_in_secs } => (
                            format!("waiting · repeats every {}", human_secs(*next_in_secs)),
                            BAIT,
                        ),
                        RunStatus::Done => ("done".to_string(), Color32::GRAY),
                        RunStatus::Stopped => ("stopped".to_string(), Color32::GRAY),
                    };
                    ui.label(format!("#{} {}", run.id, run.name));
                    ui.label(RichText::new(text).color(color).small());
                    let active = matches!(
                        run.status,
                        RunStatus::Running(_) | RunStatus::Waiting { .. }
                    );
                    if active && ui.small_button("Stop").clicked() {
                        engine.stop(run.id);
                    }
                });
            }
        });
        if ui.button("Stop all").clicked() {
            engine.stop_all();
        }
    }
}

fn mix_editor(ui: &mut egui::Ui, mix: &mut Mix) {
    let mut fraud = mix.fraud_rate * 100.0;
    let mut bait = mix.bait_rate * 100.0;
    egui::Grid::new("rates").num_columns(2).show(ui, |ui| {
        ui.label(RichText::new("Fraud").color(FRAUD));
        ui.add(egui::Slider::new(&mut fraud, 0.0..=100.0).suffix(" %"));
        ui.end_row();
        ui.label(RichText::new("False-positive bait").color(BAIT));
        ui.add(egui::Slider::new(&mut bait, 0.0..=100.0).suffix(" %"));
        ui.end_row();
    });
    mix.fraud_rate = fraud / 100.0;
    mix.bait_rate = bait / 100.0;
    let legit = (100.0 - fraud - bait).max(0.0);
    ui.label(RichText::new(format!("Legit: {legit:.1} %")).color(LEGIT));

    ui.collapsing("Fraud scenarios", |ui| {
        scenario_checkboxes(ui, &Scenario::FRAUD, &mut mix.fraud)
    });
    ui.collapsing("Bait scenarios", |ui| {
        scenario_checkboxes(ui, &Scenario::BAIT, &mut mix.bait)
    });
}

fn scenario_checkboxes(ui: &mut egui::Ui, all: &[Scenario], enabled: &mut Vec<Scenario>) {
    ui.horizontal(|ui| {
        if ui.small_button("all").clicked() {
            *enabled = all.to_vec();
        }
        if ui.small_button("none").clicked() {
            enabled.clear();
        }
    });
    for scenario in all {
        let mut on = enabled.contains(scenario);
        if ui.checkbox(&mut on, scenario_name(*scenario)).changed() {
            if on {
                enabled.push(*scenario);
            } else {
                enabled.retain(|s| s != scenario);
            }
        }
    }
}

fn live_view(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    let pct = |n: u64| {
        if st.total == 0 {
            0.0
        } else {
            100.0 * n as f64 / st.total as f64
        }
    };

    ui.horizontal(|ui| {
        metric(ui, "Active customers", s.active_customers.to_string(), None);
        metric(
            ui,
            "Pix/s (5s)",
            format!("{:.1}", st.tps(s.second, 5)),
            None,
        );
        metric(ui, "Transactions", thousands(st.total), None);
        metric(
            ui,
            "Fraud",
            format!("{} · {:.2}%", thousands(st.fraud), pct(st.fraud)),
            Some(FRAUD),
        );
        metric(
            ui,
            "Bait",
            format!("{} · {:.2}%", thousands(st.bait), pct(st.bait)),
            Some(BAIT),
        );
    });

    ui.add_space(8.0);
    let series = |pick: fn(&crate::stats::Second) -> u32| -> PlotPoints<'static> {
        let from = s.second.saturating_sub(HISTORY_SECS);
        (from..s.second)
            .map(|sec| {
                let n = st
                    .timeline
                    .iter()
                    .find(|(t, _)| *t == sec)
                    .map_or(0, |(_, c)| pick(c));
                [sec as f64 - s.second as f64, f64::from(n)]
            })
            .collect()
    };
    Plot::new("tps")
        .height(220.0)
        .legend(Legend::default())
        .include_y(0.0)
        .x_axis_label("seconds ago")
        .y_axis_label("Pix/s")
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .show(ui, |plot| {
            plot.line(Line::new("total", series(|c| c.total)).color(LEGIT));
            plot.line(Line::new("fraud", series(|c| c.fraud)).color(FRAUD));
            plot.line(Line::new("bait", series(|c| c.bait)).color(BAIT));
        });

    ui.add_space(8.0);
    ui.columns(2, |cols| {
        cols[0].heading("By scenario");
        egui::Grid::new("by_scenario")
            .striped(true)
            .num_columns(3)
            .show(&mut cols[0], |ui| {
                for (scenario, n) in &st.by_scenario {
                    ui.label(
                        RichText::new(scenario_name(*scenario)).color(scenario_color(*scenario)),
                    );
                    ui.label(thousands(*n));
                    ui.label(format!("{:.2}%", pct(*n)));
                    ui.end_row();
                }
            });
        cols[0].add_space(12.0);
        cols[0].heading("Confusion matrix");
        cols[0].label(
            RichText::new("Appears when the gate is connected: gate decision × ground truth.")
                .weak(),
        );

        cols[1].heading("Live feed");
        egui::ScrollArea::vertical()
            .id_salt("feed")
            .show(&mut cols[1], |ui| {
                egui::Grid::new("feed")
                    .striped(true)
                    .num_columns(5)
                    .show(ui, |ui| {
                        for header in ["time (BRT)", "payer", "amount", "payee key", "scenario"] {
                            ui.label(RichText::new(header).strong());
                        }
                        ui.end_row();
                        for r in &st.feed {
                            feed_row(ui, r);
                        }
                    });
            });
    });
}

fn feed_row(ui: &mut egui::Ui, r: &Record) {
    let tx = &r.transaction;
    let color = scenario_color(r.label.scenario);
    ui.label(
        tx.created_at
            .with_timezone(&brt())
            .format("%H:%M:%S")
            .to_string(),
    );
    ui.label(mask_cpf(&tx.payer.document));
    ui.label(brl(tx.amount_cents));
    ui.label(truncate(&tx.payee.key, 22));
    ui.label(RichText::new(scenario_name(r.label.scenario)).color(color));
    ui.end_row();
}

fn metric(ui: &mut egui::Ui, title: &str, value: String, color: Option<Color32>) {
    egui::Frame::group(ui.style())
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.set_min_width(150.0);
            ui.vertical(|ui| {
                ui.label(RichText::new(title).weak());
                let text = RichText::new(value).size(22.0).strong();
                ui.label(match color {
                    Some(c) => text.color(c),
                    None => text,
                });
            });
        });
}

fn scenario_name(s: Scenario) -> String {
    serde_json::to_value(s)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

fn scenario_color(s: Scenario) -> Color32 {
    if s.is_fraud() {
        FRAUD
    } else if Scenario::BAIT.contains(&s) {
        BAIT
    } else {
        Color32::GRAY
    }
}

fn mask_cpf(cpf: &str) -> String {
    if cpf.len() == 11 {
        format!("***.{}.{}-**", &cpf[3..6], &cpf[6..9])
    } else {
        cpf.to_string()
    }
}

fn brl(cents: u64) -> String {
    format!("R$ {},{:02}", thousands(cents / 100), cents % 100)
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push('.');
        }
        out.push(c);
    }
    out
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max - 1).collect::<String>())
    }
}

fn human_secs(secs: u64) -> String {
    if secs.is_multiple_of(60) {
        format!("{} min", secs / 60)
    } else {
        format!("{secs} s")
    }
}
