//! Render one dashboard frame to stdout, for documentation screenshots.
//!
//!     cargo run --example dashboard_frame > frame.txt
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use visihue_mini::progress::{Msg, State, draw};

fn main() {
    let mut state = State::default();
    for epoch in 0..3 {
        for batch in 1..=120 {
            let loss = 0.9 - 0.05 * epoch as f32 + 0.35 * ((batch as f32 * 0.7).sin()).abs();
            state.apply(Msg::Batch {
                epoch,
                epochs: 6,
                batch,
                batches: 403,
                loss,
            });
        }
        state.apply(Msg::Epoch {
            epoch,
            mean_loss: 0.42 - 0.06 * epoch as f32,
            miou: 0.92 + 0.004 * epoch as f32,
            fg_iou: 0.88 + 0.008 * epoch as f32,
        });
    }
    state.apply(Msg::Batch {
        epoch: 3,
        epochs: 6,
        batch: 37,
        batches: 403,
        loss: 0.31,
    });
    state.apply(Msg::Log(
        "distillation: mask + alpha planes, weight 0.5 band x4".into(),
    ));
    state.apply(Msg::Log("warm start: /data/runs/warm-vitb".into()));

    let backend = TestBackend::new(96, 22);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| draw(f, &state)).unwrap();
    let buffer = terminal.backend().buffer().clone();
    for y in 0..buffer.area.height {
        let mut line = String::new();
        for x in 0..buffer.area.width {
            line.push_str(buffer[(x, y)].symbol());
        }
        println!("{}", line.trim_end());
    }
}
