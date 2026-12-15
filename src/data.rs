//! Paired folder dataset: root/images/*, root/masks/*, optional root/alphas/*.

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Int, Tensor, TensorData};
use image::imageops::FilterType;

#[derive(Debug, Clone)]
pub struct Pair {
    pub image: PathBuf,
    pub mask: PathBuf,
    pub alpha: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct PairDataset {
    pub pairs: Vec<Pair>,
    pub size: usize,
    /// Cached teacher planes (`<stem>.f32`, raw float32, `size` x `size`).
    mask_targets: Option<PathBuf>,
    alpha_targets: Option<PathBuf>,
    /// Treat mask values above 127 as class 1 instead of reading them as class ids.
    binary_mask: bool,
    /// Apply deterministic training-time spatial/color augmentations when enabled.
    augment: bool,
}

/// One decoded pair: image CHW plane, mask class ids, alpha plane, stem.
type Decoded = (Vec<f32>, Vec<i64>, Vec<f32>, String);

pub struct Batch {
    pub image: Tensor<4>,
    pub mask: Tensor<3, Int>,
    pub alpha: Tensor<4>,
    /// Teacher planes for this batch, when every pair has a cached target.
    pub mask_target: Option<Tensor<4>>,
    pub alpha_target: Option<Tensor<4>>,
}

impl PairDataset {
    pub fn scan(root: &Path, size: usize) -> Result<Self, String> {
        let images = root.join("images");
        let masks = root.join("masks");
        let alphas = root.join("alphas");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&images)
            .map_err(|e| format!("read {}: {e}", images.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| is_image(p))
            .collect();
        paths.sort();
        let mut pairs = Vec::new();
        for image in paths {
            let stem = image
                .file_stem()
                .ok_or("image without stem")?
                .to_string_lossy()
                .to_string();
            let mask = masks.join(format!("{stem}.png"));
            if !mask.exists() {
                continue;
            }
            let alpha = alphas.join(format!("{stem}.png"));
            pairs.push(Pair {
                image,
                mask,
                alpha: alpha.exists().then_some(alpha),
            });
        }
        if pairs.is_empty() {
            return Err(format!(
                "no image/mask pairs under {} (expected images/ + masks/ with matching stems)",
                root.display()
            ));
        }
        Ok(Self {
            pairs,
            size,
            mask_targets: None,
            alpha_targets: None,
            binary_mask: false,
            augment: false,
        })
    }

    /// Enable deterministic training-time augmentation (flip, random crop, mild color jitter).
    pub fn with_augment(mut self, augment: bool) -> Self {
        self.augment = augment;
        self
    }

    /// Attach cached teacher planes loaded next to the pairs.
    pub fn with_targets(mut self, mask: Option<PathBuf>, alpha: Option<PathBuf>) -> Self {
        self.mask_targets = mask;
        self.alpha_targets = alpha;
        self
    }

    /// Cached teacher directories, when attached.
    pub fn target_dirs(&self) -> (Option<&Path>, Option<&Path>) {
        (self.mask_targets.as_deref(), self.alpha_targets.as_deref())
    }

    /// Read masks as binary (threshold 127) instead of class ids.
    pub fn with_binary_mask(mut self, binary: bool) -> Self {
        self.binary_mask = binary;
        self
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Dataset source key for a pair: the stem prefix before the first underscore.
    ///
    /// Mixing datasets means several "sources" live in one folder (`train_*` for HRSOD,
    /// `duts_*` for DUTS, `uhrsd_*` for UHRSD). Everything downstream — sampling and validation —
    /// needs to know which source a pair came from, and the filename is the only signal.
    pub fn source_of(&self, index: usize) -> String {
        self.pairs
            .get(index)
            .and_then(|p| p.image.file_stem())
            .map(|s| {
                let stem = s.to_string_lossy();
                stem.split('_').next().unwrap_or("default").to_string()
            })
            .unwrap_or_else(|| "default".to_string())
    }

    /// Split with each source sampled at the same rate, so validation composition stays predictable
    /// when sources are added. An unstratified split made the validation slice 87% DUTS once DUTS
    /// joined HRSOD, which silently turned val into a different metric.
    pub fn split_stratified(&self, val_frac: f64) -> (Vec<usize>, Vec<usize>) {
        let mut by_source: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        for i in 0..self.len() {
            by_source.entry(self.source_of(i)).or_default().push(i);
        }
        let mut train = Vec::new();
        let mut val = Vec::new();
        for (source, indices) in by_source {
            let order = self.shuffled(&indices, 0xC0FFEE + source.len() as u64);
            // A source of one or two pairs must still leave something to train on; taking one for
            // validation out of two pairs is fine, out of one is not.
            let n_val = if order.len() < 2 {
                0
            } else {
                (((order.len() as f64) * val_frac).round() as usize).clamp(1, order.len() - 1)
            };
            val.extend_from_slice(&order[..n_val]);
            train.extend_from_slice(&order[n_val..]);
        }
        // Datasets whose filenames carry no source prefix (`000.png`, `001.png`, ...) land one pair per
        // bucket, leaving `val` empty, and tiny datasets can leave `train` empty; fall back to the
        // plain split in either case so both `train` and `eval` keep a non-empty validation slice.
        if train.is_empty() || (val.is_empty() && val_frac > 0.0 && self.len() >= 2) {
            let (mut train, mut val) = self.split(val_frac);
            if val.is_empty() && val_frac > 0.0 && train.len() >= 2 {
                // `split` rounds `len * val_frac` down to zero on tiny datasets; move one pair
                // to validation so the non-empty-validation promise above actually holds.
                let last = train.pop().expect("len >= 2 leaves a training pair");
                val.push(last);
            }
            return (train, val);
        }
        (train, val)
    }

    /// Per-epoch sample list: shuffle, then cap the auxiliary sources only.
    ///
    /// The primary source keeps every pair; each name in `aux` contributes at most `cap`. Capping
    /// every source equally cannot change a mixture ratio when both are larger than the cap — it just
    /// shrinks the dataset (measured: cap 400 with both sources capped scored 0.8478 against 0.8677
    /// for cap 1610). What actually needs sweeping is how much auxiliary data is mixed in.
    pub fn epoch_indices(
        &self,
        train: &[usize],
        aux: &[String],
        cap: usize,
        seed: u64,
    ) -> Vec<usize> {
        let order = self.shuffled(train, seed);
        if cap == 0 || aux.is_empty() {
            return order;
        }
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut out = Vec::with_capacity(order.len());
        for index in order {
            let source = self.source_of(index);
            if !aux.contains(&source) {
                out.push(index);
                continue;
            }
            let seen = counts.entry(source).or_insert(0);
            if *seen < cap {
                *seen += 1;
                out.push(index);
            }
        }
        out
    }

    /// Deterministic shuffle of an index list; same seed gives the same order.
    pub fn shuffled(&self, idx: &[usize], seed: u64) -> Vec<usize> {
        let mut out = idx.to_vec();
        let mut state = seed | 1;
        for i in (1..out.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (state >> 33) as usize % (i + 1);
            out.swap(i, j);
        }
        out
    }

    /// Deterministic split: shuffle with a fixed LCG, no rand dependency.
    pub fn split(&self, val_frac: f64) -> (Vec<usize>, Vec<usize>) {
        let mut idx: Vec<usize> = (0..self.len()).collect();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in (1..idx.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (state >> 33) as usize % (i + 1);
            idx.swap(i, j);
        }
        let n_val =
            (((self.len() as f64) * val_frac).round() as usize).min(self.len().saturating_sub(1));
        (idx[n_val..].to_vec(), idx[..n_val].to_vec())
    }

    /// Decode and stack one batch. Pairs are decoded on a small thread pool: image decoding, not
    /// the model, dominates step time at these resolutions.
    pub fn batch(&self, indices: &[usize], device: &Device) -> Result<Batch, String> {
        self.batch_with_seed(indices, None, device)
    }

    /// Decode one training batch with an optional per-step augmentation seed. When `seed` is
    /// `Some` and `self.augment` is enabled, synchronized flip + resized crop + mild color jitter
    /// are applied across the image, mask, alpha and any cached teacher planes.
    pub fn batch_with_seed(
        &self,
        indices: &[usize],
        seed: Option<u64>,
        device: &Device,
    ) -> Result<Batch, String> {
        let n = indices.len();
        let s = self.size;
        let decoded = self.decode_parallel(indices, s)?;
        let mut images = Vec::with_capacity(n * 3 * s * s);
        let mut masks = Vec::with_capacity(n * s * s);
        let mut alphas = Vec::with_capacity(n * s * s);
        let mut stems = Vec::with_capacity(n);
        for (image, mask, alpha, stem) in decoded {
            images.extend(image);
            masks.extend(mask);
            alphas.extend(alpha);
            stems.push(stem);
        }
        let mut mask_target_vec = collect_targets(&self.mask_targets, &stems, s)?;
        let mut alpha_target_vec = collect_targets(&self.alpha_targets, &stems, s)?;

        if self.augment
            && let Some(base_seed) = seed
        {
            let mut scratch_f32 = Vec::with_capacity(s * s);
            let mut scratch_i64 = Vec::with_capacity(s * s);
            for sample in 0..n {
                let sample_seed = base_seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((indices[sample] as u64).wrapping_mul(1442695040888963407) | 1);
                let img_slice = &mut images[sample * 3 * s * s..(sample + 1) * 3 * s * s];
                let mask_slice = &mut masks[sample * s * s..(sample + 1) * s * s];
                let alpha_slice = &mut alphas[sample * s * s..(sample + 1) * s * s];
                let mt_slice = mask_target_vec
                    .as_mut()
                    .map(|v| &mut v[sample * s * s..(sample + 1) * s * s]);
                let at_slice = alpha_target_vec
                    .as_mut()
                    .map(|v| &mut v[sample * s * s..(sample + 1) * s * s]);
                augment_sample(
                    img_slice,
                    mask_slice,
                    alpha_slice,
                    mt_slice,
                    at_slice,
                    &mut scratch_f32,
                    &mut scratch_i64,
                    s,
                    sample_seed,
                );
            }
        }

        let mask_target = mask_target_vec
            .map(|v| Tensor::<4>::from_data(TensorData::new(v, [n, 1, s, s]), device));
        let alpha_target = alpha_target_vec
            .map(|v| Tensor::<4>::from_data(TensorData::new(v, [n, 1, s, s]), device));
        Ok(Batch {
            image: Tensor::<4>::from_data(TensorData::new(images, [n, 3, s, s]), device),
            mask: Tensor::<3, Int>::from_data(TensorData::new(masks, [n, s, s]), device),
            alpha: Tensor::<4>::from_data(TensorData::new(alphas, [n, 1, s, s]), device),
            mask_target,
            alpha_target,
        })
    }

    /// Decode the requested pairs across threads, preserving order.
    fn decode_parallel(&self, indices: &[usize], s: usize) -> Result<Vec<Decoded>, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, indices.len().max(1));
        let per_thread = indices.len().div_ceil(threads).max(1);
        let mut out: Vec<Option<Decoded>> = (0..indices.len()).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_id, chunk) in indices.chunks(per_thread).enumerate() {
                let base = chunk_id * per_thread;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (offset, &i) in chunk.iter().enumerate() {
                        local.push((base + offset, self.decode_one(i, s)?));
                    }
                    Ok::<_, String>(local)
                }));
            }
            let mut failure: Option<String> = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(local)) => {
                        for (slot, item) in local {
                            out[slot] = Some(item);
                        }
                    }
                    Ok(Err(err)) => failure = failure.or(Some(err)),
                    Err(_) => failure = failure.or(Some("loader thread panicked".to_string())),
                }
            }
            match failure {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })?;
        Ok(out
            .into_iter()
            .map(|item| item.expect("every index decoded"))
            .collect())
    }

    fn decode_one(&self, i: usize, s: usize) -> Result<Decoded, String> {
        let pair = self
            .pairs
            .get(i)
            .ok_or_else(|| format!("index {i} out of range"))?;
        let image = load_image(&pair.image, s)?;
        let stem = pair
            .image
            .file_stem()
            .map(|v| v.to_string_lossy().to_string())
            .unwrap_or_default();
        let luma = image::open(&pair.mask)
            .map_err(|e| format!("open {}: {e}", pair.mask.display()))?
            .resize_exact(s as u32, s as u32, FilterType::Nearest)
            .to_luma8();
        let masks: Vec<i64> = if self.binary_mask {
            luma.pixels().map(|px| i64::from(px[0] > 127)).collect()
        } else {
            luma.pixels().map(|px| px[0] as i64).collect()
        };
        let alphas: Vec<f32> = match &pair.alpha {
            Some(alpha) => {
                let a = image::open(alpha)
                    .map_err(|e| format!("open {}: {e}", alpha.display()))?
                    .resize_exact(s as u32, s as u32, FilterType::Triangle)
                    .to_luma8();
                a.pixels().map(|px| px[0] as f32 / 255.0).collect()
            }
            // No alpha channel: derive a hard matte from the mask. Under --binary-mask, 0/255 maps
            // cleanly via /255; for class-id masks, treat any non-background non-ignore id as 1.0.
            None => {
                if self.binary_mask {
                    luma.pixels().map(|px| px[0] as f32 / 255.0).collect()
                } else {
                    luma.pixels()
                        .map(|px| f32::from(px[0] > 0 && px[0] != 255))
                        .collect()
                }
            }
        };
        Ok((image, masks, alphas, stem))
    }
}

/// Raw float32 planes for the batch, or `None` when a target is missing.
fn collect_targets(
    dir: &Option<PathBuf>,
    stems: &[String],
    size: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(stems.len() * size * size);
    for stem in stems {
        let path = dir.join(format!("{stem}.f32"));
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() != size * size * 4 {
            return Err(format!(
                "{}: expected {} float32 values, got {} bytes",
                path.display(),
                size * size,
                bytes.len()
            ));
        }
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        // A single non-finite pixel in a teacher plane turns the whole model into NaN after one step.
        if values.iter().any(|v| !v.is_finite()) {
            println!(
                "teacher target {} has non-finite values; skipping distillation",
                path.display()
            );
            return Ok(None);
        }
        out.extend(values);
    }
    Ok(Some(out))
}

/// RGB image at size x size, planar CHW in [0, 1].
pub fn load_image(path: &Path, size: usize) -> Result<Vec<f32>, String> {
    let rgb = image::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .resize_exact(size as u32, size as u32, FilterType::Triangle)
        .to_rgb8();
    let mut chw = Vec::with_capacity(3 * size * size);
    for channel in 0..3 {
        chw.extend(rgb.pixels().map(|px| px[channel] as f32 / 255.0));
    }
    Ok(chw)
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "bmp")
    )
}

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32)
}

fn flip_plane_h<T>(plane: &mut [T], s: usize) {
    for y in 0..s {
        let row = &mut plane[y * s..(y + 1) * s];
        row.reverse();
    }
}

fn crop_resize_f32(
    plane: &mut [f32],
    scratch: &mut Vec<f32>,
    s: usize,
    y0: usize,
    x0: usize,
    side: usize,
) {
    scratch.clear();
    scratch.extend_from_slice(plane);
    let src = &scratch[..];
    let scale = (side.saturating_sub(1) as f32) / (s.saturating_sub(1).max(1) as f32);
    for dy in 0..s {
        let sy = y0 as f32 + dy as f32 * scale;
        let iy0 = (sy.floor() as usize).min(s - 1);
        let iy1 = (iy0 + 1).min(s - 1);
        let fy = sy - iy0 as f32;
        for dx in 0..s {
            let sx = x0 as f32 + dx as f32 * scale;
            let ix0 = (sx.floor() as usize).min(s - 1);
            let ix1 = (ix0 + 1).min(s - 1);
            let fx = sx - ix0 as f32;
            let v00 = src[iy0 * s + ix0];
            let v01 = src[iy0 * s + ix1];
            let v10 = src[iy1 * s + ix0];
            let v11 = src[iy1 * s + ix1];
            let top = v00 + (v01 - v00) * fx;
            let bot = v10 + (v11 - v10) * fx;
            plane[dy * s + dx] = top + (bot - top) * fy;
        }
    }
}

fn crop_resize_i64(
    plane: &mut [i64],
    scratch: &mut Vec<i64>,
    s: usize,
    y0: usize,
    x0: usize,
    side: usize,
) {
    scratch.clear();
    scratch.extend_from_slice(plane);
    let src = &scratch[..];
    let scale = (side as f32) / (s.max(1) as f32);
    for dy in 0..s {
        let sy = (y0 + ((dy as f32 + 0.5) * scale).floor() as usize).min(s - 1);
        for dx in 0..s {
            let sx = (x0 + ((dx as f32 + 0.5) * scale).floor() as usize).min(s - 1);
            plane[dy * s + dx] = src[sy * s + sx];
        }
    }
}

/// Synchronized training augmentation for one sample: horizontal flip, random square crop
/// (0.7..=1.0 of side, exposing frame-touching close-ups during training), and mild RGB jitter.
#[allow(clippy::too_many_arguments)]
fn augment_sample(
    image: &mut [f32],
    mask: &mut [i64],
    alpha: &mut [f32],
    mut mask_target: Option<&mut [f32]>,
    mut alpha_target: Option<&mut [f32]>,
    scratch_f32: &mut Vec<f32>,
    scratch_i64: &mut Vec<i64>,
    s: usize,
    mut seed: u64,
) {
    let area = s * s;
    // 1. Horizontal flip (p = 0.5)
    if lcg_next(&mut seed) < 0.5 {
        for c in 0..3 {
            flip_plane_h(&mut image[c * area..(c + 1) * area], s);
        }
        flip_plane_h(mask, s);
        flip_plane_h(alpha, s);
        if let Some(ref mut mt) = mask_target {
            flip_plane_h(mt, s);
        }
        if let Some(ref mut at) = alpha_target {
            flip_plane_h(at, s);
        }
    }

    // 2. Random square crop & resize (p = 0.5, scale 0.7..=1.0)
    if s >= 8 && lcg_next(&mut seed) < 0.5 {
        let frac = 0.7 + 0.3 * lcg_next(&mut seed);
        let side = ((s as f32 * frac).round() as usize).clamp(4, s);
        if side < s {
            let max_off = s - side;
            let y0 = (lcg_next(&mut seed) * (max_off + 1) as f32).floor() as usize;
            let x0 = (lcg_next(&mut seed) * (max_off + 1) as f32).floor() as usize;
            let (y0, x0) = (y0.min(max_off), x0.min(max_off));
            for c in 0..3 {
                crop_resize_f32(
                    &mut image[c * area..(c + 1) * area],
                    scratch_f32,
                    s,
                    y0,
                    x0,
                    side,
                );
            }
            crop_resize_i64(mask, scratch_i64, s, y0, x0, side);
            crop_resize_f32(alpha, scratch_f32, s, y0, x0, side);
            if let Some(ref mut mt) = mask_target {
                crop_resize_f32(mt, scratch_f32, s, y0, x0, side);
            }
            if let Some(ref mut at) = alpha_target {
                crop_resize_f32(at, scratch_f32, s, y0, x0, side);
            }
        }
    }

    // 3. Mild brightness & contrast jitter on RGB only (p = 0.5)
    if lcg_next(&mut seed) < 0.5 {
        let contrast = 0.85 + 0.30 * lcg_next(&mut seed);
        let brightness = (lcg_next(&mut seed) - 0.5) * 0.16;
        for px in image.iter_mut() {
            *px = ((*px - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn dataset() -> PairDataset {
        PairDataset {
            pairs: (0..5)
                .map(|i| Pair {
                    image: PathBuf::from(format!("{i}.jpg")),
                    mask: PathBuf::from(format!("{i}.png")),
                    alpha: None,
                })
                .collect(),
            size: 64,
            mask_targets: None,
            alpha_targets: None,
            binary_mask: true,
            augment: false,
        }
    }

    #[test]
    fn shuffle_is_a_permutation_and_seeded() {
        let data = dataset();
        let idx: Vec<usize> = (0..5).collect();
        let a = data.shuffled(&idx, 7);
        let b = data.shuffled(&idx, 7);
        let c = data.shuffled(&idx, 8);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, idx, "shuffle must stay a permutation");
        assert_eq!(a, b, "same seed must repeat");
        assert_ne!(a, c, "different seed must differ");
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;

    fn mixed() -> PairDataset {
        let mut pairs = Vec::new();
        for i in 0..8 {
            pairs.push(Pair {
                image: PathBuf::from(format!("duts_{i}.jpg")),
                mask: PathBuf::from(format!("duts_{i}.png")),
                alpha: None,
            });
        }
        for i in 0..4 {
            pairs.push(Pair {
                image: PathBuf::from(format!("train_{i}.jpg")),
                mask: PathBuf::from(format!("train_{i}.png")),
                alpha: None,
            });
        }
        PairDataset {
            pairs,
            size: 32,
            mask_targets: None,
            alpha_targets: None,
            binary_mask: true,
            augment: false,
        }
    }

    #[test]
    fn stratified_split_keeps_every_source_in_validation() {
        let data = mixed();
        let (train, val) = data.split_stratified(0.25);
        let mut sources: Vec<String> = val.iter().map(|&i| data.source_of(i)).collect();
        sources.sort();
        sources.dedup();
        assert_eq!(sources, vec!["duts".to_string(), "train".to_string()]);
        assert_eq!(train.len() + val.len(), data.len());
    }

    #[test]
    fn tiny_dataset_keeps_a_training_side() {
        let mut data = mixed();
        data.pairs.truncate(2);
        let (train, val) = data.split_stratified(0.5);
        assert!(!train.is_empty(), "training split must not be empty");
        assert_eq!(train.len() + val.len(), 2);
    }

    #[test]
    fn source_cap_balances_the_mixture() {
        let data = mixed();
        let train: Vec<usize> = (0..data.len()).collect();
        let capped = data.epoch_indices(&train, &["duts".to_string()], 4, 3);
        let duts = capped
            .iter()
            .filter(|&&i| data.source_of(i) == "duts")
            .count();
        let hrsod = capped
            .iter()
            .filter(|&&i| data.source_of(i) == "train")
            .count();
        assert_eq!(duts, 4, "cap must bound the larger source");
        assert_eq!(hrsod, 4, "smaller source keeps all its pairs");
        let uncapped = data.epoch_indices(&train, &["duts".to_string()], 0, 3);
        assert_eq!(uncapped.len(), data.len());
    }

    #[test]
    fn stratified_split_falls_back_when_stems_have_no_source_prefix() {
        let data = super::tests::dataset();
        let (train, val) = data.split_stratified(0.2);
        assert!(
            !val.is_empty(),
            "underscore-free stems must still produce a validation slice"
        );
        assert_eq!(train.len() + val.len(), data.len());
    }

    #[test]
    fn stratified_split_tiny_fallback_forces_non_empty_validation() {
        let mut data = super::tests::dataset();
        data.pairs.truncate(3);
        let (train, val) = data.split_stratified(0.1);
        assert_eq!(val.len(), 1, "3 * 0.1 rounds to 0, fallback must force 1");
        assert_eq!(train.len(), 2);
    }
}

#[cfg(test)]
mod augment_tests {
    use super::*;

    #[test]
    fn crop_only_samples_inside_the_crop_window() {
        let s = 8;
        let mut mask = vec![0i64; s * s];
        let mut alpha = vec![0.0f32; s * s];
        for y in 2..6 {
            for x in 2..6 {
                mask[y * s + x] = 7;
                alpha[y * s + x] = 1.0;
            }
        }
        let mut scratch_i64 = Vec::new();
        let mut scratch_f32 = Vec::new();
        crop_resize_i64(&mut mask, &mut scratch_i64, s, 2, 2, 4);
        crop_resize_f32(&mut alpha, &mut scratch_f32, s, 2, 2, 4);
        assert!(
            mask.iter().all(|&v| v == 7),
            "nearest crop must not pull pixels from outside the window"
        );
        assert!(
            alpha.iter().all(|&v| (v - 1.0).abs() < 1e-6),
            "bilinear crop must stay strictly within [y0, y0+side-1]"
        );
    }

    #[test]
    fn augmentation_replays_bit_identically_for_the_same_seed() {
        let s = 8;
        let area = s * s;
        let make = || {
            (
                (0..3 * area)
                    .map(|v| (v % 16) as f32 / 16.0)
                    .collect::<Vec<f32>>(),
                (0..area)
                    .map(|v| ((v / s) % 2) as i64)
                    .collect::<Vec<i64>>(),
                (0..area)
                    .map(|v| ((v / s) % 2) as f32)
                    .collect::<Vec<f32>>(),
            )
        };
        let (mut a_i, mut a_m, mut a_a) = make();
        let (mut b_i, mut b_m, mut b_a) = make();
        let (mut sf, mut si) = (Vec::new(), Vec::new());
        augment_sample(
            &mut a_i, &mut a_m, &mut a_a, None, None, &mut sf, &mut si, s, 42,
        );
        augment_sample(
            &mut b_i, &mut b_m, &mut b_a, None, None, &mut sf, &mut si, s, 42,
        );
        assert_eq!(a_i, b_i);
        assert_eq!(a_m, b_m);
        assert_eq!(a_a, b_a);
    }
}
