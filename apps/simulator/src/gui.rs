//! Control panel. One screen, top to bottom, in the order you use it:
//! pick a pack and fire it, see what is running, watch the traffic.
//! The engine starts on launch; world settings live behind ⚙.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, Id, Layout, Margin, RichText, Sense, Stroke,
    TextStyle, Theme, Vec2,
};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Line, Plot, PlotPoint, PlotPoints, Polygon, Text};

use crate::behavior::brt;
use crate::generator::Record;
use crate::live::{Engine, EngineConfig, Pack, PackFile, RunStatus, Snapshot};
use crate::mix::Mix;
use crate::model::Scenario;
use crate::stats::HISTORY_SECS;

const ACCENT: Color32 = Color32::from_rgb(37, 99, 235);
const GREEN: Color32 = Color32::from_rgb(22, 163, 74);
const FRAUD: Color32 = Color32::from_rgb(220, 38, 38);
const BAIT: Color32 = Color32::from_rgb(217, 119, 6);
const LEGIT: Color32 = Color32::from_rgb(59, 130, 246);
/// Colors for pack bands on the chart, by run id.
const BANDS: [Color32; 5] = [
    Color32::from_rgb(99, 102, 241),
    Color32::from_rgb(16, 185, 129),
    Color32::from_rgb(236, 72, 153),
    Color32::from_rgb(245, 158, 11),
    Color32::from_rgb(14, 165, 233),
];

const CARD_WIDTH: f32 = 260.0;
const TOAST_SECS: f32 = 3.5;

pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Gatekeeper · Pix traffic simulator")
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([1000.0, 700.0]),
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

struct Toast {
    text: String,
    error: bool,
    at: Instant,
}

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    All,
    Fraud,
    Bait,
    Legit,
}

/// UI intents collected while drawing, applied afterwards.
enum Action {
    Fire(usize),
    Enqueue(usize),
    Edit(usize),
    Duplicate(usize),
    Delete(usize),
    NewPack,
    Stop(u64),
    StopAll,
    RunQueue,
    ClearQueue,
    Unqueue(usize),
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
    feed_filter: Filter,
    frozen_feed: Option<VecDeque<Record>>,
    toasts: Vec<Toast>,
    actions: Vec<Action>,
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
            feed_filter: Filter::All,
            frozen_feed: None,
            toasts: Vec::new(),
            actions: Vec::new(),
        };
        app.restart_engine();
        app
    }

    fn toast(&mut self, text: impl Into<String>, error: bool) {
        self.toasts.push(Toast {
            text: text.into(),
            error,
            at: Instant::now(),
        });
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
            Err(e) => self.toast(format!("engine failed to start: {e:#}"), true),
        }
    }

    fn apply_actions(&mut self) {
        for action in std::mem::take(&mut self.actions) {
            match action {
                Action::Fire(i) => {
                    let pack = self.packs[i].clone();
                    let Some(engine) = &self.engine else { continue };
                    match engine.fire(pack.clone()) {
                        Ok(_) => self.toast(format!("▶ {} fired", pack.name), false),
                        Err(e) => self.toast(format!("{}: {e:#}", pack.name), true),
                    }
                }
                Action::Enqueue(i) => {
                    let pack = self.packs[i].clone();
                    self.toast(format!("{} added to queue", pack.name), false);
                    self.queue.push(pack);
                }
                Action::Edit(i) => {
                    self.editing = if self.editing == Some(i) {
                        None
                    } else {
                        Some(i)
                    }
                }
                Action::Duplicate(i) => {
                    let mut copy = self.packs[i].clone();
                    copy.name.push_str(" copy");
                    self.packs.insert(i + 1, copy);
                    self.editing = Some(i + 1);
                }
                Action::Delete(i) => {
                    if self.packs.len() > 1 {
                        let pack = self.packs.remove(i);
                        self.editing = None;
                        self.toast(format!("{} deleted", pack.name), false);
                    }
                }
                Action::NewPack => {
                    self.packs.push(Pack {
                        name: "New pack".into(),
                        ..Pack::defaults()[0].clone()
                    });
                    self.editing = Some(self.packs.len() - 1);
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
                Action::RunQueue => {
                    let Some(engine) = &self.engine else { continue };
                    match engine.run_queue(self.queue.clone(), self.queue_loop) {
                        Ok(_) => {
                            self.toast(format!("queue started · {} packs", self.queue.len()), false)
                        }
                        Err(e) => self.toast(format!("{e:#}"), true),
                    }
                }
                Action::ClearQueue => self.queue.clear(),
                Action::Unqueue(i) => {
                    self.queue.remove(i);
                }
                Action::Restart => {
                    self.restart_engine();
                    if self.engine.is_some() {
                        self.toast("engine restarted · counters reset", false);
                    }
                }
                Action::SavePacks => {
                    let file = PackFile {
                        packs: self.packs.clone(),
                    };
                    match file.save(&PathBuf::from(&self.settings.packs_file)) {
                        Ok(()) => self.toast(
                            format!("packs saved to {}", self.settings.packs_file),
                            false,
                        ),
                        Err(e) => self.toast(format!("{e:#}"), true),
                    }
                }
                Action::LoadPacks => {
                    match PackFile::load(&PathBuf::from(&self.settings.packs_file)) {
                        Ok(f) if !f.packs.is_empty() => {
                            self.toast(format!("{} packs loaded", f.packs.len()), false);
                            self.packs = f.packs;
                            self.editing = None;
                        }
                        Ok(_) => self.toast("file has no packs", true),
                        Err(e) => self.toast(format!("{e:#}"), true),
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

        if let Some(i) = self.editing.filter(|i| *i < self.packs.len()) {
            egui::Panel::right("editor")
                .resizable(false)
                .exact_size(380.0)
                .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(Margin::same(20)))
                .show(ui, |ui| self.editor(ui, i));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(ui.style()).inner_margin(Margin::symmetric(20, 16)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        self.launcher(ui);
                        ui.add_space(16.0);
                        match &snapshot {
                            Some(s) => self.live(ui, s),
                            None => engine_down(ui, &mut self.show_settings),
                        }
                    });
            });

        self.settings_window(&ctx);
        self.draw_toasts(&ctx);
        self.apply_actions();
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

// ---------------------------------------------------------------- header

impl App {
    fn header(&mut self, ui: &mut egui::Ui, snapshot: Option<&Snapshot>) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("Pix traffic simulator").size(22.0).strong());
                ui.label(
                    RichText::new("Fire packs of customers at the gate and watch how it copes.").weak(),
                );
            });
            ui.add_space(24.0);
            match snapshot {
                Some(s) => {
                    chip(ui, "● live", GREEN);
                    let clock = s.sim_now.with_timezone(&brt()).format("%d/%m %H:%M:%S");
                    chip(ui, &format!("clock {clock} · {}×", self.settings.speed), Color32::GRAY);
                }
                None => {
                    chip(ui, "● engine stopped", FRAUD);
                }
            }
            chip(ui, "gate: dry-run", BAIT).on_hover_text(
                "Not connected yet: transactions go to JSONL files. The confusion matrix appears once the gate answers.",
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::widgets::global_theme_preference_buttons(ui);
                if ui.button("⚙ Settings").clicked() {
                    self.show_settings = !self.show_settings;
                }
                let running = snapshot.is_some_and(|s| s.runs.iter().any(is_active));
                if running && ui.button(RichText::new("■ Stop all").color(FRAUD)).clicked() {
                    self.actions.push(Action::StopAll);
                }
            });
        });
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        egui::Window::new("Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::RIGHT_TOP, Vec2::new(-20.0, 80.0))
            .show(ctx, |ui| {
                ui.label(RichText::new("World").strong());
                egui::Grid::new("world")
                    .num_columns(2)
                    .spacing([16.0, 8.0])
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
                        ui.label("Clock speed").on_hover_text(
                            "Simulated seconds per real second. 60× = one hour per minute.",
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.settings.speed)
                                .range(0.1..=3600.0)
                                .suffix("×"),
                        );
                        ui.end_row();
                        ui.label("Output folder");
                        ui.text_edit_singleline(&mut self.settings.out_dir);
                        ui.end_row();
                    });
                ui.label(
                    RichText::new("Applying regenerates the world and resets the live counters.")
                        .small()
                        .weak(),
                );
                if ui.button("Apply and restart engine").clicked() {
                    self.actions.push(Action::Restart);
                }

                ui.separator();
                ui.label(RichText::new("Packs file").strong());
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.settings.packs_file);
                    if ui.button("Save").clicked() {
                        self.actions.push(Action::SavePacks);
                    }
                    if ui.button("Load").clicked() {
                        self.actions.push(Action::LoadPacks);
                    }
                });
            });
        self.show_settings = open;
    }

    fn draw_toasts(&mut self, ctx: &egui::Context) {
        self.toasts
            .retain(|t| t.at.elapsed().as_secs_f32() < TOAST_SECS);
        egui::Area::new(Id::unique("toasts"))
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-20.0, -20.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                for t in &self.toasts {
                    let age = t.at.elapsed().as_secs_f32();
                    let opacity = ((TOAST_SECS - age) / 0.5).clamp(0.0, 1.0);
                    let color = if t.error { FRAUD } else { GREEN };
                    egui::Frame::popup(ui.style())
                        .stroke(Stroke::new(1.0, color))
                        .inner_margin(Margin::symmetric(14, 10))
                        .multiply_with_opacity(opacity)
                        .show(ui, |ui| {
                            ui.label(RichText::new(&t.text).color(color.gamma_multiply(opacity)));
                        });
                }
            });
    }
}

// ---------------------------------------------------------------- packs

impl App {
    fn launcher(&mut self, ui: &mut egui::Ui) {
        section_title(
            ui,
            "Packs",
            "▶ fires a pack now · click the card to edit it",
        );
        egui::ScrollArea::horizontal()
            .id_salt("packs")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for i in 0..self.packs.len() {
                        self.pack_card(ui, i);
                    }
                    let new = clickable(ui, |ui| {
                        card_frame(ui, false).show(ui, |ui| {
                            ui.set_width(140.0);
                            ui.set_height(132.0);
                            ui.centered_and_justified(|ui| {
                                ui.label(RichText::new("＋ New pack").size(16.0).weak())
                            });
                        });
                    });
                    if new.clicked() {
                        self.actions.push(Action::NewPack);
                    }
                });
            });
    }

    fn pack_card(&mut self, ui: &mut egui::Ui, i: usize) {
        let pack = &self.packs[i];
        let selected = self.editing == Some(i);
        let valid = pack.validate().is_ok() && self.engine.is_some();

        let response = clickable(ui, |ui| {
            card_frame(ui, selected).show(ui, |ui| {
                ui.set_width(CARD_WIDTH);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&pack.name).strong().size(15.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let fire =
                            egui::Button::new(RichText::new("▶").color(Color32::WHITE).size(15.0))
                                .fill(if valid { ACCENT } else { Color32::GRAY })
                                .corner_radius(CornerRadius::same(16))
                                .min_size(Vec2::new(32.0, 32.0));
                        if ui
                            .add_enabled(valid, fire)
                            .on_hover_text("Fire now")
                            .clicked()
                        {
                            self.actions.push(Action::Fire(i));
                        }
                    });
                });
                ui.label(
                    RichText::new(format!(
                        "{} customers · {} · ≈{:.0} Pix/s",
                        thousands(pack.customers as u64),
                        human_secs(pack.duration_secs),
                        pack.customers as f64 / pack.mean_interval_secs
                    ))
                    .small()
                    .weak(),
                );
                ui.add_space(4.0);
                mix_bar(ui, &pack.mix, CARD_WIDTH, 8.0);
                ui.label(RichText::new(mix_summary(&pack.mix)).small());
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    if ui.small_button("＋ Queue").clicked() {
                        self.actions.push(Action::Enqueue(i));
                    }
                    if ui.small_button("⧉ Duplicate").clicked() {
                        self.actions.push(Action::Duplicate(i));
                    }
                    if let Some(every) = pack.repeat_every_secs {
                        chip(ui, &format!("↻ {}", human_secs(every)), ACCENT);
                    }
                });
            });
        });
        if response.on_hover_text("Click to edit").clicked() {
            self.actions.push(Action::Edit(i));
        }
    }

    fn editor(&mut self, ui: &mut egui::Ui, i: usize) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Edit pack").size(18.0).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Done").clicked() {
                    self.editing = None;
                }
            });
        });
        ui.add_space(8.0);

        let engine_up = self.engine.is_some();
        let can_delete = self.packs.len() > 1;
        let pack = &mut self.packs[i];

        egui::ScrollArea::vertical().show(ui, |ui| {
            field(ui, "Name", |ui| {
                ui.add(egui::TextEdit::singleline(&mut pack.name).desired_width(f32::INFINITY));
            });
            field(ui, "Simultaneous customers", |ui| {
                ui.add(egui::Slider::new(&mut pack.customers, 1..=10_000).logarithmic(true));
            });
            field(ui, "Each customer sends a Pix every", |ui| {
                ui.add(
                    egui::Slider::new(&mut pack.mean_interval_secs, 0.1..=600.0)
                        .logarithmic(true)
                        .suffix(" s")
                        .text("on average"),
                );
            });
            field(ui, "Run for", |ui| {
                ui.add(
                    egui::Slider::new(&mut pack.duration_secs, 5..=3_600)
                        .logarithmic(true)
                        .suffix(" s"),
                );
            });
            field(ui, "Repeat", |ui| {
                ui.horizontal(|ui| {
                    let mut on = pack.repeat_every_secs.is_some();
                    ui.checkbox(&mut on, "every");
                    let mut minutes = pack.repeat_every_secs.map_or(5, |s| s.div_ceil(60).max(1));
                    ui.add_enabled(
                        on,
                        egui::DragValue::new(&mut minutes)
                            .range(1..=1440)
                            .suffix(" min"),
                    );
                    pack.repeat_every_secs = on.then_some(minutes * 60);
                });
            });

            let rate = pack.customers as f64 / pack.mean_interval_secs;
            ui.label(
                RichText::new(format!(
                    "≈ {rate:.0} Pix/s · ≈ {} Pix per run",
                    thousands((rate * pack.duration_secs as f64) as u64)
                ))
                .color(ACCENT),
            );

            ui.add_space(12.0);
            ui.label(RichText::new("Traffic mix").size(15.0).strong());
            mix_editor(ui, &mut pack.mix);

            let valid = pack.validate();
            if let Err(e) = &valid {
                ui.add_space(6.0);
                ui.label(RichText::new(format!("⚠ {e:#}")).color(FRAUD));
            }

            ui.add_space(16.0);
            ui.horizontal(|ui| {
                let fire =
                    egui::Button::new(RichText::new("▶ Fire now").color(Color32::WHITE).strong())
                        .fill(ACCENT)
                        .min_size(Vec2::new(120.0, 34.0));
                if ui.add_enabled(valid.is_ok() && engine_up, fire).clicked() {
                    self.actions.push(Action::Fire(i));
                }
                if ui
                    .add_enabled(
                        valid.is_ok(),
                        egui::Button::new("＋ Queue").min_size(Vec2::new(0.0, 34.0)),
                    )
                    .clicked()
                {
                    self.actions.push(Action::Enqueue(i));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            can_delete,
                            egui::Button::new(RichText::new("Delete").color(FRAUD)),
                        )
                        .clicked()
                    {
                        self.actions.push(Action::Delete(i));
                    }
                });
            });
        });
    }
}

// ---------------------------------------------------------------- live

impl App {
    fn live(&mut self, ui: &mut egui::Ui, s: &Snapshot) {
        ui.columns(2, |cols| {
            self.running_card(&mut cols[0], s);
            self.queue_card(&mut cols[1]);
        });
        ui.add_space(16.0);
        kpis(ui, s);
        ui.add_space(16.0);
        chart(ui, s);
        ui.add_space(16.0);
        ui.columns(2, |cols| {
            scenarios_card(&mut cols[0], s);
            cols[0].add_space(16.0);
            card_frame(&cols[0], false).show(&mut cols[0], |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("Confusion matrix").size(15.0).strong());
                ui.label(
                    RichText::new(
                        "Gate decision × ground truth. Shows up once the gate is connected.",
                    )
                    .weak(),
                );
            });
            self.feed_card(&mut cols[1], s);
        });
    }

    fn running_card(&mut self, ui: &mut egui::Ui, s: &Snapshot) {
        card_frame(ui, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height(110.0);
            ui.label(RichText::new("Now running").size(15.0).strong());
            let active: Vec<_> = s.runs.iter().filter(|r| is_active(r)).collect();
            if active.is_empty() {
                ui.add_space(8.0);
                ui.label(RichText::new("Nothing running. Fire a pack above.").weak());
                return;
            }
            for run in active {
                let segment = s
                    .segments
                    .iter()
                    .rev()
                    .find(|seg| seg.run_id == run.id && seg.end.is_none());
                ui.horizontal(|ui| {
                    let color = band_color(run.id);
                    ui.label(RichText::new("●").color(color));
                    ui.label(RichText::new(&run.name).strong());
                    match (&run.status, segment) {
                        (RunStatus::Waiting { next_in_secs }, _) => {
                            ui.label(
                                RichText::new(format!(
                                    "waiting · repeats every {}",
                                    human_secs(*next_in_secs)
                                ))
                                .weak(),
                            );
                        }
                        (RunStatus::Running(detail), Some(seg)) => {
                            if detail != &run.name {
                                ui.label(RichText::new(detail).weak());
                            }
                            let left = (seg.start + seg.duration_secs).saturating_sub(s.second);
                            let bar = egui::ProgressBar::new(seg.progress(s.second))
                                .desired_width(160.0)
                                .desired_height(8.0)
                                .fill(color)
                                .corner_radius(CornerRadius::same(4));
                            ui.add(bar);
                            ui.label(
                                RichText::new(format!("{} left", human_secs(left)))
                                    .small()
                                    .weak(),
                            );
                        }
                        _ => {}
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Stop").clicked() {
                            self.actions.push(Action::Stop(run.id));
                        }
                    });
                });
            }
        });
    }

    fn queue_card(&mut self, ui: &mut egui::Ui) {
        card_frame(ui, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height(110.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Queue").size(15.0).strong());
                ui.label(RichText::new("packs run one after another").small().weak());
            });
            if self.queue.is_empty() {
                ui.add_space(8.0);
                ui.label(RichText::new("Empty. Use ＋ Queue on a pack to plan a sequence, e.g. normal → bait → attack.").weak());
                return;
            }
            ui.horizontal_wrapped(|ui| {
                for (i, pack) in self.queue.iter().enumerate() {
                    if i > 0 {
                        ui.label(RichText::new("→").weak());
                    }
                    let resp = chip(ui, &format!("{} ✕", pack.name), ACCENT).interact(Sense::click());
                    if resp.on_hover_text("Remove from queue").clicked() {
                        self.actions.push(Action::Unqueue(i));
                    }
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let run = egui::Button::new(RichText::new("▶ Run queue").color(Color32::WHITE)).fill(ACCENT);
                if ui.add_enabled(self.engine.is_some(), run).clicked() {
                    self.actions.push(Action::RunQueue);
                }
                ui.checkbox(&mut self.queue_loop, "loop");
                if ui.button("Clear").clicked() {
                    self.actions.push(Action::ClearQueue);
                }
            });
        });
    }

    fn feed_card(&mut self, ui: &mut egui::Ui, s: &Snapshot) {
        card_frame(ui, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new("Live feed").size(15.0).strong());
                ui.add_space(8.0);
                for (filter, label) in [
                    (Filter::All, "All"),
                    (Filter::Fraud, "Fraud"),
                    (Filter::Bait, "Bait"),
                    (Filter::Legit, "Legit"),
                ] {
                    ui.selectable_value(&mut self.feed_filter, filter, label);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let paused = self.frozen_feed.is_some();
                    if ui
                        .button(if paused { "▶ Resume" } else { "⏸ Pause" })
                        .clicked()
                    {
                        self.frozen_feed = if paused {
                            None
                        } else {
                            Some(s.stats.feed.clone())
                        };
                    }
                });
            });
            let feed = self.frozen_feed.as_ref().unwrap_or(&s.stats.feed);
            let rows: Vec<&Record> = feed
                .iter()
                .filter(|r| self.feed_filter.matches(r.label.scenario))
                .collect();
            if rows.is_empty() {
                ui.add_space(8.0);
                ui.label(RichText::new("No transactions yet.").weak());
                return;
            }
            TableBuilder::new(ui)
                .id_salt("feed")
                .striped(true)
                .max_scroll_height(420.0)
                .column(Column::exact(68.0))
                .column(Column::exact(118.0))
                .column(Column::exact(104.0))
                .column(Column::remainder().clip(true))
                .column(Column::exact(150.0))
                .header(22.0, |mut h| {
                    for title in ["Time", "Customer", "Amount", "Payee key", "Scenario"] {
                        h.col(|ui| {
                            ui.label(RichText::new(title).small().weak());
                        });
                    }
                })
                .body(|body| {
                    body.rows(28.0, rows.len(), |mut row| {
                        let r = rows[row.index()];
                        let tx = &r.transaction;
                        row.col(|ui| {
                            ui.label(
                                tx.created_at
                                    .with_timezone(&brt())
                                    .format("%H:%M:%S")
                                    .to_string(),
                            );
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(mask_cpf(&tx.payer.document)).monospace());
                        });
                        row.col(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(brl(tx.amount_cents)).strong());
                            });
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&tx.payee.key).weak());
                        });
                        row.col(|ui| {
                            scenario_chip(ui, r.label.scenario);
                        });
                    });
                });
        });
    }
}

impl Filter {
    fn matches(self, s: Scenario) -> bool {
        match self {
            Filter::All => true,
            Filter::Fraud => s.is_fraud(),
            Filter::Bait => Scenario::BAIT.contains(&s),
            Filter::Legit => s == Scenario::Legit,
        }
    }
}

fn engine_down(ui: &mut egui::Ui, show_settings: &mut bool) {
    card_frame(ui, false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("The engine is not running.")
                .size(16.0)
                .strong(),
        );
        ui.label("Check the settings (output folder, world size) and apply to start it again.");
        if ui.button("⚙ Open settings").clicked() {
            *show_settings = true;
        }
    });
}

fn kpis(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    let pct = |n: u64| {
        if st.total == 0 {
            0.0
        } else {
            100.0 * n as f64 / st.total as f64
        }
    };
    let items: [(&str, f64, String, Option<Color32>); 5] = [
        (
            "Active customers",
            s.active_customers as f64,
            "acting right now".into(),
            None,
        ),
        (
            "Pix per second",
            st.tps(s.second, 5),
            "average of last 5 s".into(),
            None,
        ),
        (
            "Transactions",
            st.total as f64,
            "since the engine started".into(),
            None,
        ),
        (
            "Fraud",
            st.fraud as f64,
            format!("{:.2}% of traffic", pct(st.fraud)),
            Some(FRAUD),
        ),
        (
            "False-positive bait",
            st.bait as f64,
            format!("{:.2}% of traffic", pct(st.bait)),
            Some(BAIT),
        ),
    ];
    ui.columns(items.len(), |cols| {
        for (ui, (title, value, sub, color)) in cols.iter_mut().zip(items) {
            card_frame(ui, false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(title).weak());
                let shown = ui.ctx().animate_value_with_time(
                    Id::unique(("kpi", title)),
                    value as f32,
                    0.35,
                );
                let text = if title == "Pix per second" {
                    format!("{shown:.1}")
                } else {
                    thousands(shown.round() as u64)
                };
                let big = RichText::new(text).size(28.0).strong();
                ui.label(match color {
                    Some(c) => big.color(c),
                    None => big,
                });
                ui.label(RichText::new(sub).small().weak());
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
    let x = |sec: u64| sec as f64 - now as f64;
    let series = |pick: fn(&crate::stats::Second) -> u32| -> Vec<[f64; 2]> {
        (from..now)
            .map(|sec| [x(sec), f64::from(pick(&at(sec)))])
            .collect()
    };
    let total = series(|c| c.total);
    let ymax = total.iter().map(|p| p[1]).fold(1.0, f64::max) * 1.25;

    card_frame(ui, false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Throughput").size(15.0).strong());
            ui.label(
                RichText::new(
                    "Pix per second · last 2 min · shaded bands show which pack was running",
                )
                .small()
                .weak(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                legend_dot(ui, "bait", BAIT);
                legend_dot(ui, "fraud", FRAUD);
                legend_dot(ui, "total", LEGIT);
            });
        });
        Plot::new("tps")
            .height(240.0)
            .include_x(-(HISTORY_SECS as f64))
            .include_x(0.0)
            .include_y(0.0)
            .include_y(ymax)
            .x_axis_formatter(|mark, _| {
                if mark.value == 0.0 {
                    "now".into()
                } else {
                    format!("{:.0}s", mark.value)
                }
            })
            .show_axes([true, true])
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .show(ui, |plot| {
                for seg in &s.segments {
                    let start = x(seg.start.max(from));
                    let end = x(seg.end.unwrap_or(now));
                    if end <= start {
                        continue;
                    }
                    let color = band_color(seg.run_id);
                    let rect = vec![[start, 0.0], [end, 0.0], [end, ymax], [start, ymax]];
                    plot.polygon(
                        Polygon::new(&seg.pack, PlotPoints::from(rect))
                            .fill_color(color.gamma_multiply(0.12))
                            .stroke(Stroke::NONE)
                            .allow_hover(false),
                    );
                    plot.text(
                        Text::new(
                            &seg.pack,
                            PlotPoint::new(start, ymax),
                            RichText::new(format!(" {}", seg.pack)).small().color(color),
                        )
                        .anchor(Align2::LEFT_TOP)
                        .allow_hover(false),
                    );
                }
                plot.line(
                    Line::new("total", PlotPoints::from(total.clone()))
                        .color(LEGIT)
                        .width(2.0)
                        .fill(0.0)
                        .fill_alpha(0.15),
                );
                plot.line(
                    Line::new("fraud", PlotPoints::from(series(|c| c.fraud)))
                        .color(FRAUD)
                        .width(2.0),
                );
                plot.line(
                    Line::new("bait", PlotPoints::from(series(|c| c.bait)))
                        .color(BAIT)
                        .width(2.0),
                );
            });
    });
}

fn scenarios_card(ui: &mut egui::Ui, s: &Snapshot) {
    let st = &s.stats;
    card_frame(ui, false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("By scenario").size(15.0).strong());
        if st.total == 0 {
            ui.label(RichText::new("No transactions yet.").weak());
            return;
        }
        let mut rows: Vec<_> = st.by_scenario.iter().collect();
        rows.sort_by(|a, b| b.1.cmp(a.1));
        let max = rows
            .iter()
            .filter(|(s, _)| **s != Scenario::Legit)
            .map(|(_, n)| **n)
            .max()
            .unwrap_or(1);
        egui::Grid::new("by_scenario")
            .num_columns(4)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                for (scenario, n) in rows {
                    scenario_chip(ui, *scenario);
                    // Legit dominates; bars are relative to the largest non-legit scenario.
                    let share = if *scenario == Scenario::Legit {
                        1.0
                    } else {
                        *n as f32 / max as f32
                    };
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(180.0, 8.0), Sense::hover());
                    ui.painter()
                        .rect_filled(rect, 4.0, ui.visuals().faint_bg_color);
                    let mut fill = rect;
                    fill.set_width(rect.width() * share.clamp(0.02, 1.0));
                    ui.painter()
                        .rect_filled(fill, 4.0, scenario_color(*scenario));
                    ui.label(RichText::new(thousands(*n)).strong());
                    ui.label(
                        RichText::new(format!("{:.2}%", 100.0 * *n as f64 / st.total as f64))
                            .weak(),
                    );
                    ui.end_row();
                }
            });
    });
}

// ---------------------------------------------------------------- widgets

fn mix_editor(ui: &mut egui::Ui, mix: &mut Mix) {
    let mut fraud = mix.fraud_rate * 100.0;
    let mut bait = mix.bait_rate * 100.0;
    mix_bar(ui, mix, ui.available_width(), 12.0);
    ui.label(RichText::new(mix_summary(mix)).small());
    ui.add_space(6.0);
    egui::Grid::new("rates")
        .num_columns(2)
        .spacing([12.0, 8.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Fraud").color(FRAUD));
            ui.add(
                egui::Slider::new(&mut fraud, 0.0..=100.0)
                    .suffix(" %")
                    .max_decimals(1),
            );
            ui.end_row();
            ui.label(RichText::new("Bait").color(BAIT)).on_hover_text(
                "Legitimate transactions that look suspicious, to measure false positives.",
            );
            ui.add(
                egui::Slider::new(&mut bait, 0.0..=100.0)
                    .suffix(" %")
                    .max_decimals(1),
            );
            ui.end_row();
        });
    // Keep the total at 100%: the slider being moved wins, the other gives way.
    if fraud != mix.fraud_rate * 100.0 {
        bait = bait.min(100.0 - fraud);
    } else {
        fraud = fraud.min(100.0 - bait);
    }
    mix.fraud_rate = fraud / 100.0;
    mix.bait_rate = bait / 100.0;

    ui.add_space(6.0);
    ui.label(RichText::new("Fraud scenarios").color(FRAUD).strong());
    scenario_toggles(ui, &Scenario::FRAUD, &mut mix.fraud);
    ui.add_space(6.0);
    ui.label(RichText::new("Bait scenarios").color(BAIT).strong());
    scenario_toggles(ui, &Scenario::BAIT, &mut mix.bait);
}

/// Scenarios as toggle chips: click to turn on/off.
fn scenario_toggles(ui: &mut egui::Ui, all: &[Scenario], enabled: &mut Vec<Scenario>) {
    ui.horizontal_wrapped(|ui| {
        for scenario in all {
            let on = enabled.contains(scenario);
            let color = scenario_color(*scenario);
            let text = RichText::new(scenario_label(*scenario))
                .small()
                .color(if on { Color32::WHITE } else { color });
            let button = egui::Button::new(text)
                .fill(if on { color } else { Color32::TRANSPARENT })
                .stroke(Stroke::new(1.0, color))
                .corner_radius(CornerRadius::same(12));
            if ui.add(button).clicked() {
                if on {
                    enabled.retain(|s| s != scenario);
                } else {
                    enabled.push(*scenario);
                }
            }
        }
    });
}

fn mix_bar(ui: &mut egui::Ui, mix: &Mix, width: f32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let legit = (1.0 - mix.fraud_rate - mix.bait_rate).max(0.0) as f32;
    let painter = ui.painter();
    painter.rect_filled(rect, height / 2.0, LEGIT.gamma_multiply(0.35));
    let mut x = rect.left() + rect.width() * legit;
    for (share, color) in [(mix.bait_rate as f32, BAIT), (mix.fraud_rate as f32, FRAUD)] {
        let w = rect.width() * share;
        if w > 0.0 {
            let seg = egui::Rect::from_min_size(egui::pos2(x, rect.top()), Vec2::new(w, height));
            painter.rect_filled(seg, height / 2.0, color);
            x += w;
        }
    }
}

fn mix_summary(mix: &Mix) -> String {
    let legit = (1.0 - mix.fraud_rate - mix.bait_rate).max(0.0);
    format!(
        "{} legit · {} fraud · {} bait",
        pct_label(legit),
        pct_label(mix.fraud_rate),
        pct_label(mix.bait_rate)
    )
}

fn pct_label(share: f64) -> String {
    let p = share * 100.0;
    if p == p.round() {
        format!("{p:.0}%")
    } else {
        format!("{p:.1}%")
    }
}

fn field(ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.label(RichText::new(label).weak());
    add(ui);
    ui.add_space(6.0);
}

fn section_title(ui: &mut egui::Ui, title: &str, hint: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).size(17.0).strong());
        ui.label(RichText::new(hint).small().weak());
    });
    ui.add_space(4.0);
}

/// A region that is clickable as a whole while its child widgets keep their
/// own clicks (the region is registered behind them).
fn clickable(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) -> egui::Response {
    let response = ui
        .scope_builder(egui::UiBuilder::new().sense(Sense::click()), add)
        .response;
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn card_frame(ui: &egui::Ui, selected: bool) -> egui::Frame {
    let v = ui.visuals();
    egui::Frame::new()
        .fill(v.window_fill)
        .stroke(if selected {
            Stroke::new(2.0, ACCENT)
        } else {
            v.widgets.noninteractive.bg_stroke
        })
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(14))
}

fn chip(ui: &mut egui::Ui, text: &str, color: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.15))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| ui.label(RichText::new(text).small().color(color)))
        .response
}

fn scenario_chip(ui: &mut egui::Ui, s: Scenario) {
    chip(ui, &scenario_label(s), scenario_color(s));
}

fn legend_dot(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(RichText::new(text).small().weak());
    ui.label(RichText::new("●").color(color));
}

fn setup_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.slider_width = 200.0;
        for (text_style, size) in [
            (TextStyle::Heading, 20.0),
            (TextStyle::Body, 14.0),
            (TextStyle::Button, 14.0),
            (TextStyle::Monospace, 13.0),
            (TextStyle::Small, 11.5),
        ] {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = size;
            }
        }
        let radius = CornerRadius::same(8);
        let w = &mut style.visuals.widgets;
        for state in [
            &mut w.noninteractive,
            &mut w.inactive,
            &mut w.hovered,
            &mut w.active,
            &mut w.open,
        ] {
            state.corner_radius = radius;
        }
        style.visuals.window_corner_radius = CornerRadius::same(12);
        style.visuals.selection.bg_fill = ACCENT;
    });
    ctx.style_mut_of(Theme::Light, |style| {
        style.visuals.panel_fill = Color32::from_rgb(241, 244, 249);
        style.visuals.window_fill = Color32::WHITE;
        style.visuals.faint_bg_color = Color32::from_rgb(236, 240, 246);
        style.visuals.widgets.noninteractive.bg_stroke =
            Stroke::new(1.0, Color32::from_rgb(226, 232, 240));
    });
    ctx.style_mut_of(Theme::Dark, |style| {
        style.visuals.panel_fill = Color32::from_rgb(15, 17, 22);
        style.visuals.window_fill = Color32::from_rgb(24, 27, 34);
        style.visuals.faint_bg_color = Color32::from_rgb(34, 38, 47);
        style.visuals.widgets.noninteractive.bg_stroke =
            Stroke::new(1.0, Color32::from_rgb(40, 44, 54));
    });
}

// ---------------------------------------------------------------- helpers

fn is_active(run: &crate::live::RunInfo) -> bool {
    matches!(
        run.status,
        RunStatus::Running(_) | RunStatus::Waiting { .. }
    )
}

fn band_color(run_id: u64) -> Color32 {
    BANDS[(run_id as usize) % BANDS.len()]
}

fn scenario_color(s: Scenario) -> Color32 {
    if s.is_fraud() {
        FRAUD
    } else if Scenario::BAIT.contains(&s) {
        BAIT
    } else {
        GREEN
    }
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
