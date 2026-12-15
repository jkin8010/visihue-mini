//! ONNX export: one captured forward pass, lowered to a static-shape ONNX graph.
//!
//! ponytail: the exported graph is memory-free and halting-free — the prototype bank's
//! top-k/gather and the adaptive readouts stay host-side. Add them when the exporter
//! lowers Gather/TopK and per-sample control flow.

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use burn_onnx::export::OnnxExporter;

use crate::config::MiniConfig;
use crate::model::{ForwardOpts, VisiHueMini};

/// Deterministic, non-symmetric input: the ONNX check replays the same bytes.
pub fn reference_input(size: usize, device: &Device) -> Tensor<4> {
    let values: Vec<f32> = (0..3 * size * size)
        .map(|i| ((i * 37) % 251) as f32 / 250.0 - 0.5)
        .collect();
    Tensor::<4>::from_data(TensorData::new(values, [1, 3, size, size]), device)
}

/// Export `[1,3,S,S] -> (mask, alpha, class)` at a single fixed loop count.
///
/// With `check`, the same input is run through the Burn model and written next to the
/// graph as `<out>.ref/`, so `scripts/check_onnx.py` can diff Burn against ONNX Runtime.
pub fn export(cfg: &MiniConfig, model: VisiHueMini, out: &Path, check: bool) -> Result<(), String> {
    let device = Device::default();
    let sample = reference_input(cfg.img_size, &device);
    let loops = cfg.loops;
    let onnx = OnnxExporter::new()
        .export(&model, sample.clone(), |m: &VisiHueMini, x: Tensor<4>| {
            let o = m.forward(
                x,
                cfg,
                None,
                &ForwardOpts {
                    loops,
                    adaptive: false,
                },
            );
            (o.mask, o.alpha, o.class)
        })
        .map_err(|e| format!("onnx export: {e}"))?;

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    onnx.save(out)
        .map_err(|e| format!("save {}: {e}", out.display()))?;
    println!(
        "wrote {} ({} bytes, {} loops, {}x{})",
        out.display(),
        onnx.as_bytes().len(),
        loops,
        cfg.img_size,
        cfg.img_size
    );

    if check {
        let dir = reference_dir(out);
        std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let result = model.forward(
            sample.clone(),
            cfg,
            None,
            &ForwardOpts {
                loops,
                adaptive: false,
            },
        );
        let mut shapes = serde_json::json!({
            "size": cfg.img_size,
            "loops": loops,
        });
        shapes["input"] = serde_json::json!(dump(&dir, "input", sample)?);
        shapes["mask"] = serde_json::json!(dump(&dir, "mask", result.mask)?);
        shapes["alpha"] = serde_json::json!(dump(&dir, "alpha", result.alpha)?);
        shapes["class"] = serde_json::json!(dump(&dir, "class", result.class)?);
        std::fs::write(
            dir.join("shapes.json"),
            serde_json::to_string_pretty(&shapes).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write shapes: {e}"))?;
        println!("reference tensors -> {}", dir.display());
    }
    Ok(())
}

/// Write one tensor as raw little-endian f32; returns its shape.
fn dump<const D: usize>(dir: &Path, name: &str, tensor: Tensor<D>) -> Result<Vec<usize>, String> {
    let data = tensor.into_data();
    let dims = data.shape().to_vec();
    let values = data
        .as_slice::<f32>()
        .map_err(|e| format!("{name} readback: {e:?}"))?;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.f32")), bytes)
        .map_err(|e| format!("write {name}: {e}"))?;
    Ok(dims)
}

fn reference_dir(out: &Path) -> PathBuf {
    let mut name = out
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".ref");
    out.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackboneSize;

    #[test]
    fn exports_a_graph_and_its_reference() {
        let mut cfg = MiniConfig::for_backbone(BackboneSize::VitS);
        cfg.img_size = 32;
        cfg.num_classes = 3;
        cfg.mask_grid = 8;
        cfg.loops = 1;
        cfg.max_loops = 1;
        let device = Device::default();
        let model = VisiHueMini::from_weights(&cfg, &device, None).expect("model");
        let out = std::env::temp_dir().join("visihue-mini-export-test.onnx");
        export(&cfg, model, &out, true).expect("export");
        let bytes = std::fs::read(&out).expect("read graph");
        assert!(bytes.len() > 1024, "graph is {} bytes", bytes.len());
        assert!(reference_dir(&out).join("shapes.json").exists());
    }
}
