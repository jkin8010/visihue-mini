//! Builds the prototype bank: per-class mean of the frozen backbone's patch
//! tokens, taken where the ground-truth mask says that class is.

use burn::tensor::Device;
use image::imageops::FilterType;

use crate::config::MiniConfig;
use crate::data::PairDataset;
use crate::memory::ProtoBank;

pub fn build(
    dataset: &PairDataset,
    cfg: &MiniConfig,
    device: &Device,
    limit: Option<usize>,
    weights: Option<&std::path::Path>,
) -> Result<ProtoBank, String> {
    let grid = cfg.patch_grid();
    let c = cfg.num_classes;
    let d = cfg.d_model;
    let model = crate::model::VisiHueMini::from_weights(cfg, device, weights)?;
    let mut sums = vec![0.0f32; c * d];
    let mut counts = vec![0usize; c];

    let n = limit.unwrap_or(dataset.len()).min(dataset.len());
    for i in 0..n {
        let batch = dataset.batch(&[i], device)?;
        let feats = model
            .backbone
            .forward_features(model.backbone_input(batch.image), None);
        let tokens: Vec<f32> = feats
            .patch_tokens
            .reshape([grid * grid, d])
            .into_data()
            .as_slice::<f32>()
            .map_err(|e| format!("token readback: {e:?}"))?
            .to_vec();

        let labels = image::open(&dataset.pairs[i].mask)
            .map_err(|e| format!("open mask: {e}"))?
            .resize_exact(grid as u32, grid as u32, FilterType::Nearest)
            .to_luma8();

        for (patch, px) in labels.pixels().enumerate() {
            let cls = px[0] as usize;
            if cls >= c || px[0] == 255 {
                continue;
            }
            counts[cls] += 1;
            let row = &tokens[patch * d..(patch + 1) * d];
            let dst = &mut sums[cls * d..(cls + 1) * d];
            for (s, t) in dst.iter_mut().zip(row) {
                *s += t;
            }
        }
    }

    let mut rows = vec![0.0f32; c * d];
    let mut seen = 0usize;
    for cls in 0..c {
        if counts[cls] == 0 {
            continue;
        }
        seen += 1;
        for j in 0..d {
            rows[cls * d + j] = sums[cls * d + j] / counts[cls] as f32;
        }
    }
    if seen == 0 {
        return Err("bank build saw no labelled patches".into());
    }
    Ok(ProtoBank::from_rows(rows, c, d, device))
}
