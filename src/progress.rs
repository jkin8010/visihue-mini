//! Live training dashboard: a ratatui view fed by a channel, so the training loop never touches
//! the terminal directly.
//!
//! Enabled with `--tui`. When stdout is not a TTY the dashboard stays off and plain log lines are
//! used, so `nohup ... > run.log` keeps working.

use std::io::IsTerminal;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline};
use ratatui::{Frame, Terminal};

#[derive(Debug, Clone)]
pub enum Msg {
    Batch {
        epoch: usize,
        epochs: usize,
        batch: usize,
        batches: usize,
        loss: f32,
    },
    Epoch {
        epoch: usize,
        mean_loss: f32,
        miou: f32,
        fg_iou: f32,
    },
    Log(String),
    Done,
}

#[derive(Debug, Default)]
pub struct State {
    pub epochs: usize,
    pub epoch: usize,
    pub batch: usize,
    pub batches: usize,
    pub loss: f32,
    pub mean_loss: f32,
    pub miou: f32,
    pub fg_iou: f32,
    pub history: Vec<u64>,
    pub lines: Vec<String>,
    pub finished: bool,
}

impl State {
    pub fn apply(&mut self, msg: Msg) {
        match msg {
            Msg::Batch {
                epoch,
                epochs,
                batch,
                batches,
                loss,
            } => {
                self.epoch = epoch;
                self.epochs = epochs;
                self.batch = batch;
                self.batches = batches;
                self.loss = loss;
                self.history.push((loss.clamp(0.0, 4.0) * 25.0) as u64);
                if self.history.len() > 400 {
                    self.history.remove(0);
                }
            }
            Msg::Epoch {
                epoch,
                mean_loss,
                miou,
                fg_iou,
            } => {
                self.epoch = epoch;
                self.mean_loss = mean_loss;
                self.miou = miou;
                self.fg_iou = fg_iou;
                self.lines.push(format!(
                    "epoch {epoch} done: loss {mean_loss:.4} mIoU {miou:.4} fgIoU {fg_iou:.4}"
                ));
            }
            Msg::Log(line) => {
                self.lines.push(line);
                if self.lines.len() > 200 {
                    self.lines.remove(0);
                }
            }
            Msg::Done => self.finished = true,
        }
    }

    pub fn progress(&self) -> f64 {
        if self.batches == 0 {
            return 0.0;
        }
        (self.batch as f64 / self.batches as f64).clamp(0.0, 1.0)
    }
}

/// Draw one frame; separated from the event loop so it can be snapshot-tested.
pub fn draw(frame: &mut Frame, state: &State) {
    let chunks = Layout::vertical([
        Constraint::Length(3),
        Constraint::Length(3),
        Constraint::Min(4),
        Constraint::Length(8),
    ])
    .split(frame.area());

    let title = if state.finished {
        " training - finished ".to_string()
    } else {
        format!(
            " training - epoch {}/{} batch {}/{} ",
            state.epoch + 1,
            state.epochs.max(1),
            state.batch,
            state.batches.max(1)
        )
    };
    let gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(title))
        .gauge_style(Style::default().fg(Color::Green))
        .ratio(state.progress());
    frame.render_widget(gauge, chunks[0]);

    let summary = Paragraph::new(Line::from(vec![
        Span::styled("loss ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:.4}", state.loss),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw("   "),
        Span::styled("mean ", Style::default().fg(Color::DarkGray)),
        Span::raw(format!("{:.4}", state.mean_loss)),
        Span::raw("   "),
        Span::styled("mIoU ", Style::default().fg(Color::DarkGray)),
        Span::raw(format!("{:.4}", state.miou)),
        Span::raw("   "),
        Span::styled("fgIoU ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:.4}", state.fg_iou),
            Style::default().fg(Color::Cyan),
        ),
    ]))
    .block(Block::default().borders(Borders::ALL).title(" metrics "));
    frame.render_widget(summary, chunks[1]);

    let spark = Sparkline::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" loss per batch "),
        )
        .data(&state.history)
        .max(100)
        .style(Style::default().fg(Color::Yellow));
    frame.render_widget(spark, chunks[2]);

    let tail: Vec<Line> = state
        .lines
        .iter()
        .rev()
        .take(6)
        .rev()
        .map(|l| Line::from(l.clone()))
        .collect();
    frame.render_widget(
        Paragraph::new(tail).block(Block::default().borders(Borders::ALL).title(" log ")),
        chunks[3],
    );
}

pub struct Dashboard {
    tx: Sender<Msg>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Dashboard {
    /// Start the dashboard. Returns `None` when `--tui` is off or stdout is not a terminal.
    pub fn start(enabled: bool) -> Option<Self> {
        if !enabled || !std::io::stdout().is_terminal() {
            return None;
        }
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || run_loop(rx));
        Some(Self {
            tx,
            handle: Some(handle),
        })
    }

    pub fn send(&self, msg: Msg) {
        let _ = self.tx.send(msg);
    }

    pub fn log(&self, line: impl Into<String>) {
        self.send(Msg::Log(line.into()));
    }

    pub fn finish(mut self) {
        let _ = self.tx.send(Msg::Done);
        std::thread::sleep(Duration::from_millis(250));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_loop(rx: Receiver<Msg>) {
    let mut terminal = match Terminal::new(CrosstermBackend::new(std::io::stdout())) {
        Ok(t) => t,
        Err(_) => return,
    };
    let mut state = State::default();
    loop {
        match rx.recv_timeout(Duration::from_millis(120)) {
            Ok(Msg::Done) => {
                state.apply(Msg::Done);
                let _ = terminal.draw(|f| draw(f, &state));
                break;
            }
            Ok(msg) => state.apply(msg),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        let _ = terminal.draw(|f| draw(f, &state));
    }
    let _ = terminal.show_cursor();
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    #[test]
    fn dashboard_renders_progress_and_metrics() {
        let mut state = State::default();
        state.apply(Msg::Batch {
            epoch: 1,
            epochs: 4,
            batch: 25,
            batches: 100,
            loss: 0.5,
        });
        state.apply(Msg::Epoch {
            epoch: 1,
            mean_loss: 0.42,
            miou: 0.93,
            fg_iou: 0.88,
        });
        let backend = TestBackend::new(80, 20);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, &state)).unwrap();
        let text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<Vec<_>>()
            .join("");
        assert!(text.contains("epoch 2/4"), "header missing");
        assert!(text.contains("25/100"), "batch counter missing");
        assert!(text.contains("0.42"), "mean loss missing");
        assert!(text.contains("0.88"), "fgIoU missing");
    }
}
