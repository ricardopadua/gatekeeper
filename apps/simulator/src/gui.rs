//! Control panel. Left: packs (run, stop, queue). Right: what the traffic
//! looks like right now. Everything else (world settings, pack details)
//! stays out of the way until asked for.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, Id, Layout, Margin, RichText, Sense, Stroke,
    TextStyle, Theme, Vec2,
};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Line, Plot, PlotPoints};

use crate::behavior::brt;
use crate::generator::Record;
use crate::live::{Engine, EngineConfig, Pack, PackFile, RunStatus, Snapshot};
use crate::model::Scenario;
use crate::stats::HISTORY_SECS;

const ACCENT: Color32 = Color32::from_rgb(59, 130, 246);
const FRAUD: Color32 = Color32::from_rgb(239, 68, 68);
const BAIT: Color32 = Color32::from_rgb(245, 158, 11);
const OK: Color32 = Color32::from_rgb(34, 197, 94);
const TOAST_SECS: f32 = 3.0;

pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Gatekeeper · Pix traffic simulator")
            .with_inner_size([1320.0, 860.0])
            .with_min_inner_size([980.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native(
        "gk-sim",
        options,
        Box::new(|cc| {
            setup_style(&cc.egui_ctx);
            Ok(Box::new(App::new()))
        }),
    )
}

// ---------------------------------------------------------------- state

struct Settings {
    pool: usize,
    seed: u64,
    speed: f64,
    out_dir: String,
    packs_file: String,
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Feed,
    Scenarios,
}

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    All,
    Fraud,
    Bait,
}

/// UI intents collected while drawing, applied afterwards.
enum Action {
    Run(usize),
    Stop(u64),
    StopAll,
    Enqueue(usize),
    Unqueue(usize),
    RunQueue,
    Edit(usize),
    Duplicate(usize),
    Delete(usize),
    NewPack,
    Restart,
    SavePacks,
    LoadPacks,
}

struct App {
    settings: Settings,
    show_settings: bool,
    engine: Option<Engine>,
    packs: Vec<Pack>,
    editing: Option<usize>,
    queue: Vec<Pack>,
    queue_loop: bool,
    tab: Tab,
    filter: Filter,
    frozen_feed: Option<VecDeque<Record>>,
    toast: Option<(String, bool, Instant)>,
    actions: Vec<Action>,
    capture: Option<Capture>,
}

impl App {
    fn new() -> App {
        let settings = Settings {
            pool: 10_000,
            seed: 42,
            speed: 1.0,
            out_dir: "data/live".into(),
            packs_file: "packs.toml".into(),
        };
        let packs = PackFile::load(&PathBuf::from(&settings.packs_file))
            .ok()
            .map(|f| f.packs)
            .filter(|p| !p.is_empty())
            .unwrap_or_else(Pack::defaults);
        let mut app = App {
            settings,
            show_settings: false,
            engine: None,
            packs,
            editing: None,
            queue: Vec::new(),
            queue_loop: false,
            tab: Tab::Feed,
            filter: Filter::All,
            frozen_feed: None,
            toast: None,
            actions: Vec::new(),
            capture: Capture::from_env(),
        };
        app.restart_engine();
        if let Some(capture) = &app.capture {
            app.actions.extend(capture.demo_actions());
        }
        app
    }

    fn notify(&mut self, text: impl Into<String>, error: bool) {
        self.toast = Some((text.into(), error, Instant::now()));
    }

    fn restart_engine(&mut self) {
        self.engine = None; // stops runs and flushes the previous sink
        self.frozen_feed = None;
        let cfg = EngineConfig {
            pool: self.settings.pool,
            seed: self.settings.seed,
            speed: self.settings.speed,
            out_dir: PathBuf::from(&self.settings.out_dir),
        };
        match Engine::start(cfg) {
            Ok(engine) => self.engine = Some(engine),
            Err(e) => self.notify(format!("Engine failed to start: {e:#}"), true),
        }
    }

    fn apply_actions(&mut self) {
        for action in std::mem::take(&mut self.actions) {
            match action {
                Action::Run(i) => {
                    let pack = self.packs[i].clone();
                    if let Some(engine) = &self.engine
                        && let Err(e) = engine.fire(pack.clone())
                    {
                        self.notify(format!("{}: {e:#}", pack.name), true);
                    }
                }
                Action::Stop(id) => {
                    if let Some(e) = &self.engine {
                        e.stop(id);
                    }
                }
                Action::StopAll => {
                    if let Some(e) = &self.engine {
                        e.stop_all();
                    }
                }
                Action::Enqueue(i) => self.queue.push(self.packs[i].clone()),
                Action::Unqueue(i) => {
                    self.queue.remove(i);
                }
                Action::RunQueue => {
                    if let Some(engine) = &self.engine {
                        match engine.run_queue(self.queue.clone(), self.queue_loop) {
                            Ok(_) => self.queue.clear(),
                            Err(e) => self.notify(format!("{e:#}"), true),
                        }
                    }
                }
                Action::Edit(i) => self.editing = Some(i),
                Action::Duplicate(i) => {
                    let mut copy = self.packs[i].clone();
                    copy.name.push_str(" copy");
                    self.packs.insert(i + 1, copy);
                    self.editing = Some(i + 1);
                }
                Action::Delete(i) => {
                    if self.packs.len() > 1 {
                        self.packs.remove(i);
                        self.editing = None;
                    }
                }
                Action::NewPack => {
                    self.packs.push(Pack {
                        name: "New pack".into(),
                        ..Pack::defaults()[0].clone()
                    });
                    self.editing = Some(self.packs.len() - 1);
                }
                Action::Restart => {
                    self.restart_engine();
                    if self.engine.is_some() {
                        self.notify("Engine restarted", false);
                    }
                }
                Action::SavePacks => {
                    let file = PackFile {
                        packs: self.packs.clone(),
                    };
                    match file.save(&PathBuf::from(&self.settings.packs_file)) {
                        Ok(()) => {
                            self.notify(format!("Saved to {}", self.settings.packs_file), false)
                        }
                        Err(e) => self.notify(format!("{e:#}"), true),
                    }
                }
                Action::LoadPacks => {
                    match PackFile::load(&PathBuf::from(&self.settings.packs_file)) {
                        Ok(f) if !f.packs.is_empty() => {
                            self.notify(format!("Loaded {} packs", f.packs.len()), false);
                            self.packs = f.packs;
                            self.editing = None;
                        }
                        Ok(_) => self.notify("File has no packs", true),
                        Err(e) => self.notify(format!("{e:#}"), true),
                    }
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let snapshot = self.engine.as_ref().map(Engine::snapshot);
        let ctx = ui.ctx().clone();

        egui::Panel::top("header")
            .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin::symmetric(20, 12)))
            .show(ui, |ui| self.header(ui, snapshot.as_ref()));

        egui::Panel::left("packs")
            .resizable(false)
            .exact_size(330.0)
            .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin::symmetric(16, 16)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.packs_list(ui, snapshot.as_ref());
                    ui.add_space(20.0);
                    self.queue_box(ui);
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(ui.style()).inner_margin(Margin::symmetric(24, 20)))
            .show(ui, |ui| match &snapshot {
                Some(s) => self.monitor(ui, s),
                None => {
                    ui.label(RichText::new("Engine stopped. Check Settings.").color(FRAUD));
                }
            });

        self.editor_modal(&ctx);
        self.settings_modal(&ctx);
        self.draw_toast(&ctx);
        self.apply_actions();
        if let Some(capture) = &mut self.capture {
            capture.tick(&ctx);
        }
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

// ---------------------------------------------------------------- header

impl App {
    fn header(&mut self, ui: &mut egui::Ui, snapshot: Option<&Snapshot>) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Gatekeeper").size(17.0).strong());
            ui.label(RichText::new("Pix traffic simulator").size(17.0).weak());
            ui.add_space(20.0);
            if let Some(s) = snapshot {
                dot(ui, OK);
                let clock = s.sim_now.with_timezone(&brt()).format("%d/%m %H:%M:%S");
                ui.label(RichText::new(format!("Live · {clock}")).weak());
            }
            ui.add_space(12.0);
            ui.label(RichText::new("Gate: dry-run").weak())
                .on_hover_text("Not connected yet: transactions are written to JSONL files.");

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Settings").clicked() {
                    self.show_settings = true;
                }
                let busy = snapshot.is_some_and(|s| s.runs.iter().any(is_active));
                if busy && ui.button("Stop all").clicked() {
                    self.actions.push(Action::StopAll);
                }
            });
        });
    }
}

// ---------------------------------------------------------------- packs

impl App {
    fn packs_list(&mut self, ui: &mut egui::Ui, snapshot: Option<&Snapshot>) {
        ui.horizontal(|ui| {
            caption(ui, "PACKS");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.link("New").clicked() {
                    self.actions.push(Action::NewPack);
                }
            });
        });
        ui.add_space(4.0);

        for i in 0..self.packs.len() {
            let pack = &self.packs[i];
            let state = snapshot.and_then(|s| pack_state(s, &pack.name));
            let can_run = self.engine.is_some() && pack.validate().is_ok();

            let row = egui::Frame::new()
                .fill(ui.visuals().window_fill)
                .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&pack.name).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| match &state {
                            Some(st) => {
                                if ui.button("Stop").clicked() {
                                    self.actions.push(Action::Stop(st.run_id));
                                }
                            }
                            None => {
                                let run =
                                    egui::Button::new(RichText::new("Run").color(Color32::WHITE))
                                        .fill(ACCENT);
                                if ui.add_enabled(can_run, run).clicked() {
                                    self.actions.push(Action::Run(i));
                                }
                            }
                        });
                    });
                    match &state {
                        Some(st) => {
                            ui.add(
                                egui::ProgressBar::new(st.progress)
                                    .desired_height(4.0)
                                    .fill(ACCENT)
                                    .corner_radius(CornerRadius::same(2)),
                            );
                            ui.label(RichText::new(&st.label).small().weak());
                        }
                        None => {
                            ui.label(RichText::new(pack_summary(pack)).small().weak());
                        }
                    }
                    ui.horizontal(|ui| {
                        if ui.link(RichText::new("Edit").small()).clicked() {
                            self.actions.push(Action::Edit(i));
                        }
                        if ui.link(RichText::new("Add to queue").small()).clicked() {
                            self.actions.push(Action::Enqueue(i));
                        }
                    });
                });
            row.response.on_hover_cursor(egui::CursorIcon::Default);
            ui.add_space(6.0);
        }
    }

    fn queue_box(&mut self, ui: &mut egui::Ui) {
        caption(ui, "QUEUE");
        ui.add_space(4.0);
        if self.queue.is_empty() {
            ui.label(
                RichText::new("Use \"Add to queue\" to run packs in sequence.")
                    .small()
                    .weak(),
            );
            return;
        }
        for (i, pack) in self.queue.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{}.", i + 1)).weak());
                ui.label(&pack.name);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.link(RichText::new("remove").small()).clicked() {
                        self.actions.push(Action::Unqueue(i));
                    }
                });
            });
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.engine.is_some(), egui::Button::new("Run queue"))
                .clicked()
            {
                self.actions.push(Action::RunQueue);
            }
            ui.checkbox(&mut self.queue_loop, "Loop");
        });
    }

    fn editor_modal(&mut self, ctx: &egui::Context) {
        let Some(i) = self.editing.filter(|i| *i < self.packs.len()) else {
            return;
        };
        let can_delete = self.packs.len() > 1;
        let pack = &mut self.packs[i];
        let mut close = false;

        let modal = egui::Modal::new(Id::unique("editor")).show(ctx, |ui| {
            ui.set_width(440.0);
            ui.label(RichText::new("Edit pack").size(16.0).strong());
            ui.add_space(12.0);

            egui::Grid::new("pack")
                .num_columns(2)
                .spacing([16.0, 10.0])
                .show(ui, |ui| {
                    ui.label("Name");
                    ui.add(egui::TextEdit::singleline(&mut pack.name).desired_width(240.0));
                    ui.end_row();
                    ui.label("Customers at once");
                    ui.add(
                        egui::DragValue::new(&mut pack.customers)
                            .range(1..=100_000)
                            .speed(10),
                    );
                    ui.end_row();
                    ui.label("Pix every");
                    ui.add(
                        egui::DragValue::new(&mut pack.mean_interval_secs)
                            .range(0.05..=3600.0)
                            .speed(0.1)
                            .suffix(" s per customer"),
                    );
                    ui.end_row();
                    ui.label("Duration");
                    ui.add(
                        egui::DragValue::new(&mut pack.duration_secs)
                            .range(1..=86_400)
                            .suffix(" s"),
                    );
                    ui.end_row();
                    ui.label("Repeat");
                    ui.horizontal(|ui| {
                        let mut on = pack.repeat_every_secs.is_some();
                        ui.checkbox(&mut on, "every");
                        let mut minutes =
                            pack.repeat_every_secs.map_or(5, |s| s.div_ceil(60).max(1));
                        ui.add_enabled(
                            on,
                            egui::DragValue::new(&mut minutes)
                                .range(1..=1440)
                                .suffix(" min"),
                        );
                        pack.repeat_every_secs = on.then_some(minutes * 60);
                    });
                    ui.end_row();
                    ui.label("Fraud");
                    percent(ui, &mut pack.mix.fraud_rate);
                    ui.end_row();
                    ui.label("Bait").on_hover_text(
                        "Legitimate transactions that look suspicious (false-positive bait).",
                    );
                    percent(ui, &mut pack.mix.bait_rate);
                    ui.end_row();
                });
            ui.label(
                RichText::new(format!(
                    "≈ {:.0} Pix/s",
                    pack.customers as f64 / pack.mean_interval_secs
                ))
                .small()
                .weak(),
            );

            ui.add_space(8.0);
            egui::CollapsingHeader::new("Scenarios")
                .default_open(false)
                .show(ui, |ui| {
                    scenario_checks(ui, "Fraud", &Scenario::FRAUD, &mut pack.mix.fraud);
                    ui.add_space(6.0);
                    scenario_checks(ui, "Bait", &Scenario::BAIT, &mut pack.mix.bait);
                });

            if let Err(e) = pack.validate() {
                ui.add_space(6.0);
                ui.label(RichText::new(format!("{e:#}")).color(FRAUD).small());
            }

            ui.add_space(12.0);
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        can_delete,
                        egui::Button::new(RichText::new("Delete").color(FRAUD)).frame(false),
                    )
                    .clicked()
                {
                    self.actions.push(Action::Delete(i));
                }
                if ui.button("Duplicate").clicked() {
                    self.actions.push(Action::Duplicate(i));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Done").color(Color32::WHITE))
                                .fill(ACCENT),
                        )
                        .clicked()
                    {
                        close = true;
                    }
                });
            });
        });
        if close || modal.should_close() {
            self.editing = None;
        }
    }

    fn settings_modal(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        let mut close = false;
        let modal = egui::Modal::new(Id::unique("settings")).show(ctx, |ui| {
            ui.set_width(420.0);
            ui.label(RichText::new("Settings").size(16.0).strong());
            ui.add_space(12.0);
            egui::Grid::new("settings")
                .num_columns(2)
                .spacing([16.0, 10.0])
                .show(ui, |ui| {
                    ui.label("Customers in world");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.pool)
                            .range(1..=1_000_000)
                            .speed(100),
                    );
                    ui.end_row();
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut self.settings.seed));
                    ui.end_row();
                    ui.label("Clock speed")
                        .on_hover_text("Simulated seconds per real second.");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.speed)
                            .range(0.1..=3600.0)
                            .suffix("×"),
                    );
                    ui.end_row();
                    ui.label("Output folder");
                    ui.text_edit_singleline(&mut self.settings.out_dir);
                    ui.end_row();
                    ui.label("Packs file");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.packs_file)
                                .desired_width(140.0),
                        );
                        if ui.button("Save").clicked() {
                            self.actions.push(Action::SavePacks);
                        }
                        if ui.button("Load").clicked() {
                            self.actions.push(Action::LoadPacks);
                        }
                    });
                    ui.end_row();
                    ui.label("Theme");
                    egui::widgets::global_theme_preference_buttons(ui);
                    ui.end_row();
                });
            ui.add_space(12.0);
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Restart resets the world and counters.")
                        .small()
                        .weak(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                    if ui.button("Restart engine").clicked() {
                        self.actions.push(Action::Restart);
                        close = true;
                    }
                });
            });
        });
        if close || modal.should_close() {
            self.show_settings = false;
        }
    }

    fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some((text, error, at)) = &self.toast else {
            return;
        };
        if at.elapsed().as_secs_f32() > TOAST_SECS {
            self.toast = None;
            return;
        }
        egui::Area::new(Id::unique("toast"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -24.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .inner_margin(Margin::symmetric(14, 8))
                    .show(ui, |ui| {
                        let text = RichText::new(text.as_str());
                        ui.label(if *error { text.color(FRAUD) } else { text });
                    });
            });
    }
}

// ---------------------------------------------------------------- monitor

impl App {
    fn monitor(&mut self, ui: &mut egui::Ui, s: &Snapshot) {
        stats_row(ui, s);
        ui.add_space(20.0);
        chart(ui, s);
        ui.add_space(20.0);

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Feed, "Live feed");
            ui.selectable_value(&mut self.tab, Tab::Scenarios, "By scenario");
            if self.tab == Tab::Feed {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let paused = self.frozen_feed.is_some();
                    if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                        self.frozen_feed = if paused {
                            None
                        } else {
                            Some(s.stats.feed.clone())
                        };
                    }
                    ui.separator();
                    for (f, label) in [
                        (Filter::Bait, "Bait"),
                        (Filter::Fraud, "Fraud"),
                        (Filter::All, "All"),
                    ] {
                        ui.selectable_value(&mut self.filter, f, label);
                    }
                });
            }
        });
        ui.add_space(6.0);
        match self.tab {
            Tab::Feed => self.feed(ui, s),
            Tab::Scenarios => scenarios_table(ui, s),
        }
    }

    fn feed(&mut self, ui: &mut egui::Ui, s: &Snapshot) {
        let feed = self.frozen_feed.as_ref().unwrap_or(&s.stats.feed);
        let rows: Vec<&Record> = feed
            .iter()
            .filter(|r| match self.filter {
                Filter::All => true,
                Filter::Fraud => r.label.is_fraud,
                Filter::Bait => Scenario::BAIT.contains(&r.label.scenario),
            })
            .collect();
        if rows.is_empty() {
            ui.label(RichText::new("No transactions yet. Run a pack on the left.").weak());
            return;
        }
        TableBuilder::new(ui)
            .id_salt("feed")
            .striped(true)
            .auto_shrink(false)
            .column(Column::exact(80.0))
            .column(Column::exact(140.0))
            .column(Column::exact(120.0))
            .column(Column::remainder())
            .header(24.0, |mut h| {
                for title in ["TIME", "CUSTOMER", "AMOUNT", "SCENARIO"] {
                    h.col(|ui| caption(ui, title));
                }
            })
            .body(|body| {
                body.rows(26.0, rows.len(), |mut row| {
                    let r = rows[row.index()];
                    let tx = &r.transaction;
                    row.col(|ui| {
                        ui.label(
                            RichText::new(
                                tx.created_at
                                    .with_timezone(&brt())
                                    .format("%H:%M:%S")
                                    .to_string(),
                            )
                            .weak(),
                        );
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(mask_cpf(&tx.payer.document)).monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(brl(tx.amount_cents)).monospace());
                    });
                    row.col(|ui| scenario_label_ui(ui, r.label.scenario));
                });
            });
    }
}

fn stats_row(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    let pct = |n: u64| {
        if st.total == 0 {
            0.0
        } else {
            100.0 * n as f64 / st.total as f64
        }
    };
    let items = [
        ("PIX / SECOND", format!("{:.1}", st.tps(s.second, 5)), None),
        ("TRANSACTIONS", thousands(st.total), None),
        ("FRAUD", format!("{:.2}%", pct(st.fraud)), Some(FRAUD)),
        ("BAIT", format!("{:.2}%", pct(st.bait)), Some(BAIT)),
    ];
    ui.horizontal(|ui| {
        for (i, (title, value, color)) in items.into_iter().enumerate() {
            if i > 0 {
                ui.add_space(28.0);
                ui.separator();
                ui.add_space(28.0);
            }
            ui.vertical(|ui| {
                caption(ui, title);
                let color = color.unwrap_or_else(|| ui.visuals().strong_text_color());
                ui.label(RichText::new(value).size(26.0).monospace().color(color));
            });
        }
    });
}

fn chart(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    let now = s.second;
    let from = now.saturating_sub(HISTORY_SECS);
    let at = |sec: u64| {
        st.timeline
            .iter()
            .find(|(t, _)| *t == sec)
            .map(|(_, c)| *c)
            .unwrap_or_default()
    };
    let series = |pick: fn(&crate::stats::Second) -> u32| -> PlotPoints<'static> {
        (from..now)
            .map(|sec| [sec as f64 - now as f64, f64::from(pick(&at(sec)))])
            .collect()
    };

    ui.horizontal(|ui| {
        caption(ui, "PIX PER SECOND · LAST 2 MIN");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            legend(ui, "Bait", BAIT);
            legend(ui, "Fraud", FRAUD);
            legend(ui, "Total", ACCENT);
        });
    });
    Plot::new("tps")
        .height(220.0)
        .include_x(-(HISTORY_SECS as f64))
        .include_x(0.0)
        .include_y(0.0)
        .include_y(5.0)
        .x_axis_formatter(|m, _| {
            if m.value == 0.0 {
                "now".into()
            } else {
                format!("{:.0}s", m.value)
            }
        })
        .show_grid([false, true])
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .show(ui, |plot| {
            plot.line(
                Line::new("Total", series(|c| c.total))
                    .color(ACCENT)
                    .width(1.5),
            );
            plot.line(
                Line::new("Fraud", series(|c| c.fraud))
                    .color(FRAUD)
                    .width(1.5),
            );
            plot.line(Line::new("Bait", series(|c| c.bait)).color(BAIT).width(1.5));
        });
}

fn scenarios_table(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    if st.total == 0 {
        ui.label(RichText::new("No transactions yet.").weak());
        return;
    }
    let mut rows: Vec<_> = st.by_scenario.iter().collect();
    rows.sort_by(|a, b| b.1.cmp(a.1));
    TableBuilder::new(ui)
        .id_salt("scenarios")
        .striped(true)
        .auto_shrink(false)
        .column(Column::exact(220.0))
        .column(Column::exact(100.0))
        .column(Column::remainder())
        .header(24.0, |mut h| {
            for title in ["SCENARIO", "COUNT", "SHARE"] {
                h.col(|ui| caption(ui, title));
            }
        })
        .body(|body| {
            body.rows(26.0, rows.len(), |mut row| {
                let (scenario, n) = rows[row.index()];
                row.col(|ui| scenario_label_ui(ui, *scenario));
                row.col(|ui| {
                    ui.label(RichText::new(thousands(*n)).monospace());
                });
                row.col(|ui| {
                    ui.label(
                        RichText::new(format!("{:.2}%", 100.0 * *n as f64 / st.total as f64))
                            .monospace()
                            .weak(),
                    );
                });
            });
        });
}

// ---------------------------------------------------------------- widgets

/// What a pack row shows while it runs.
struct PackState {
    run_id: u64,
    progress: f32,
    label: String,
}

fn pack_state(s: &Snapshot, name: &str) -> Option<PackState> {
    if let Some(seg) = s
        .segments
        .iter()
        .rev()
        .find(|seg| seg.end.is_none() && seg.pack == name)
    {
        let left = (seg.start + seg.duration_secs).saturating_sub(s.second);
        return Some(PackState {
            run_id: seg.run_id,
            progress: seg.progress(s.second),
            label: format!("Running · {} left", human_secs(left)),
        });
    }
    s.runs
        .iter()
        .find(|r| r.name == name && matches!(r.status, RunStatus::Waiting { .. }))
        .map(|r| {
            let every = match r.status {
                RunStatus::Waiting { next_in_secs } => next_in_secs,
                _ => 0,
            };
            PackState {
                run_id: r.id,
                progress: 0.0,
                label: format!("Waiting · repeats every {}", human_secs(every)),
            }
        })
}

fn pack_summary(pack: &Pack) -> String {
    format!(
        "{} customers · {} · {} fraud · {} bait",
        thousands(pack.customers as u64),
        human_secs(pack.duration_secs),
        pct_label(pack.mix.fraud_rate),
        pct_label(pack.mix.bait_rate),
    )
}

/// A 0..1 rate edited as a percentage.
fn percent(ui: &mut egui::Ui, rate: &mut f64) {
    let mut p = *rate * 100.0;
    ui.add(
        egui::DragValue::new(&mut p)
            .range(0.0..=100.0)
            .speed(0.5)
            .max_decimals(1)
            .suffix(" %"),
    );
    *rate = p / 100.0;
}

fn scenario_checks(ui: &mut egui::Ui, title: &str, all: &[Scenario], enabled: &mut Vec<Scenario>) {
    ui.label(RichText::new(title).weak());
    egui::Grid::new(title)
        .num_columns(2)
        .spacing([24.0, 4.0])
        .show(ui, |ui| {
            for (i, scenario) in all.iter().enumerate() {
                let mut on = enabled.contains(scenario);
                if ui.checkbox(&mut on, scenario_label(*scenario)).changed() {
                    if on {
                        enabled.push(*scenario);
                    } else {
                        enabled.retain(|s| s != scenario);
                    }
                }
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });
}

/// Dot + name, laid out in the caller's row (table cells are already horizontal).
fn scenario_label_ui(ui: &mut egui::Ui, s: Scenario) {
    let color = if s.is_fraud() {
        FRAUD
    } else if Scenario::BAIT.contains(&s) {
        BAIT
    } else {
        ui.visuals().weak_text_color()
    };
    dot(ui, color);
    ui.label(scenario_label(s));
}

fn caption(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).small().weak().strong());
}

fn dot(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, color);
}

fn legend(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(RichText::new(text).small().weak());
    dot(ui, color);
    ui.add_space(8.0);
}

fn setup_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(12.0, 4.0);
        style.spacing.interact_size.y = 26.0;
        for (text_style, size) in [
            (TextStyle::Heading, 18.0),
            (TextStyle::Body, 14.0),
            (TextStyle::Button, 13.5),
            (TextStyle::Monospace, 13.5),
            (TextStyle::Small, 11.0),
        ] {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = size;
            }
        }
        let w = &mut style.visuals.widgets;
        for state in [
            &mut w.noninteractive,
            &mut w.inactive,
            &mut w.hovered,
            &mut w.active,
            &mut w.open,
        ] {
            state.corner_radius = CornerRadius::same(5);
        }
        style.visuals.window_corner_radius = CornerRadius::same(8);
        style.visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
        style.visuals.hyperlink_color = ACCENT;
    });
    ctx.style_mut_of(Theme::Dark, |style| {
        let v = &mut style.visuals;
        v.panel_fill = Color32::from_rgb(14, 16, 20);
        v.window_fill = Color32::from_rgb(21, 24, 30);
        v.extreme_bg_color = Color32::from_rgb(10, 12, 15);
        v.faint_bg_color = Color32::from_rgb(19, 22, 27);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(35, 39, 48));
    });
    ctx.style_mut_of(Theme::Light, |style| {
        let v = &mut style.visuals;
        v.panel_fill = Color32::from_rgb(247, 248, 250);
        v.window_fill = Color32::WHITE;
        v.faint_bg_color = Color32::from_rgb(243, 244, 246);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(228, 231, 236));
    });
}

// ---------------------------------------------------------------- helpers

fn is_active(run: &crate::live::RunInfo) -> bool {
    matches!(
        run.status,
        RunStatus::Running(_) | RunStatus::Waiting { .. }
    )
}

/// `FAKE_CALL_CENTER` → `Fake call center`.
fn scenario_label(s: Scenario) -> String {
    let raw = serde_json::to_value(s)
        .ok()
        .and_then(|v| v.as_str().map(str::to_lowercase))
        .unwrap_or_default();
    let mut text = raw.replace('_', " ");
    if let Some(first) = text.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    text
}

fn pct_label(share: f64) -> String {
    let p = share * 100.0;
    if p == p.round() {
        format!("{p:.0}%")
    } else {
        format!("{p:.1}%")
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

fn human_secs(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s} s"),
        s if s.is_multiple_of(60) => format!("{} min", s / 60),
        s => format!("{}m{:02}s", s / 60, s % 60),
    }
}

// ---------------------------------------------------------------- capture

/// Screenshot for visual review: `GK_SIM_SCREENSHOT=shot.ppm gk-sim` runs a
/// couple of packs, saves the window as PPM after `GK_SIM_SCREENSHOT_AFTER`
/// seconds (default 8) and exits. `GK_SIM_SCREENSHOT_EDIT=1` opens the editor.
struct Capture {
    path: PathBuf,
    after: Duration,
    started: Instant,
    requested: bool,
    done: Arc<AtomicBool>,
}

impl Capture {
    fn from_env() -> Option<Capture> {
        let path = std::env::var_os("GK_SIM_SCREENSHOT")?;
        let after = std::env::var("GK_SIM_SCREENSHOT_AFTER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8.0);
        Some(Capture {
            path: PathBuf::from(path),
            after: Duration::from_secs_f64(after),
            started: Instant::now(),
            requested: false,
            done: Arc::default(),
        })
    }

    fn demo_actions(&self) -> Vec<Action> {
        let mut actions = vec![
            Action::Run(0),
            Action::Run(2),
            Action::Enqueue(1),
            Action::Enqueue(2),
        ];
        if std::env::var_os("GK_SIM_SCREENSHOT_EDIT").is_some() {
            actions.push(Action::Edit(0));
        }
        actions
    }

    fn tick(&mut self, ctx: &egui::Context) {
        if self.done.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.requested || self.started.elapsed() < self.after {
            return;
        }
        self.requested = true;
        let (path, done, repaint) = (self.path.clone(), Arc::clone(&self.done), ctx.clone());
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
            egui::ScreenshotCallback::new(move |image| {
                let (w, h) = (image.width(), image.height());
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                for px in image.pixels() {
                    ppm.extend_from_slice(&[px.r(), px.g(), px.b()]);
                }
                if let Err(e) = std::fs::write(&path, ppm) {
                    eprintln!("screenshot: {e}");
                }
                done.store(true, Ordering::Relaxed);
                repaint.request_repaint();
            }),
        ));
    }
}
