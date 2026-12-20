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
    /// Stamp synthetic poster overlays (colored banners, corner badges, high-contrast text bars)
    /// into low-overlap margins with target `mask=0, alpha=0` during training augmentation.
    poster_aug: bool,
    /// Probability of pasting a resized secondary foreground subject from `donor_pool` onto the
    /// sample with union foreground GT (teaches clean multi-object preservation).
    copypaste_prob: f32,
    /// Training-split indices eligible as copy-paste donors (prevents validation leakage).
    donor_pool: Vec<usize>,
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
            poster_aug: false,
            copypaste_prob: 0.0,
            donor_pool: Vec::new(),
        })
    }

    /// Enable deterministic training-time augmentation (flip, random crop, mild color jitter).
    pub fn with_augment(mut self, augment: bool) -> Self {
        self.augment = augment;
        self
    }

    /// Enable synthetic poster-overlay negative augmentation (banners, corner badges, text bars).
    pub fn with_poster_aug(mut self, poster_aug: bool) -> Self {
        self.poster_aug = poster_aug;
        self
    }

    /// Enable multi-subject copy-paste augmentation sampled strictly from `donor_pool`.
    pub fn with_copypaste(mut self, prob: f32, donor_pool: Vec<usize>) -> Self {
        self.copypaste_prob = prob.clamp(0.0, 1.0);
        self.donor_pool = donor_pool;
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
                let mut mt_slice = mask_target_vec
                    .as_mut()
                    .map(|v| &mut v[sample * s * s..(sample + 1) * s * s]);
                let mut at_slice = alpha_target_vec
                    .as_mut()
                    .map(|v| &mut v[sample * s * s..(sample + 1) * s * s]);
                augment_sample(
                    img_slice,
                    mask_slice,
                    alpha_slice,
                    mt_slice.as_deref_mut(),
                    at_slice.as_deref_mut(),
                    &mut scratch_f32,
                    &mut scratch_i64,
                    s,
                    sample_seed,
                );
                if self.copypaste_prob > 0.0 && !self.donor_pool.is_empty() {
                    let mut cp_seed = sample_seed ^ 0x9E37_79B9_7F4A_7C15;
                    if lcg_next(&mut cp_seed) < self.copypaste_prob {
                        let pick = (lcg_next(&mut cp_seed) * self.donor_pool.len() as f32).floor()
                            as usize;
                        let donor_idx = self.donor_pool[pick.min(self.donor_pool.len() - 1)];
                        if donor_idx != indices[sample] {
                            match self.decode_one(donor_idx, s) {
                                Ok((d_img, d_mask, d_alpha, _)) => paste_secondary_subject(
                                    img_slice,
                                    mask_slice,
                                    alpha_slice,
                                    mt_slice.as_deref_mut(),
                                    at_slice.as_deref_mut(),
                                    &d_img,
                                    &d_mask,
                                    &d_alpha,
                                    s,
                                    cp_seed,
                                ),
                                Err(err) => eprintln!(
                                    "copypaste donor decode failed for idx {donor_idx}: {err}"
                                ),
                            }
                        }
                    }
                }
                if self.poster_aug {
                    apply_poster_overlays(
                        img_slice,
                        mask_slice,
                        alpha_slice,
                        mt_slice,
                        at_slice,
                        s,
                        sample_seed ^ 0xBF58_476D_1CE4_E5B9,
                    );
                }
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

/// Alpha-composite a resized foreground cutout from a donor training sample into a corner/side
/// region with Porter-Duff union targets (`mask = 1`, `alpha = over`) so the model learns to
/// keep secondary foreground subjects cleanly at 1.0 rather than collapsing them into ghosts.
#[allow(clippy::too_many_arguments)]
fn paste_secondary_subject(
    image: &mut [f32],
    mask: &mut [i64],
    alpha: &mut [f32],
    mut mask_target: Option<&mut [f32]>,
    mut alpha_target: Option<&mut [f32]>,
    donor_img: &[f32],
    donor_mask: &[i64],
    donor_alpha: &[f32],
    s: usize,
    mut seed: u64,
) {
    let area = s * s;
    let (mut y_min, mut y_max, mut x_min, mut x_max) = (s, 0usize, s, 0usize);
    for y in 0..s {
        for x in 0..s {
            if donor_alpha[y * s + x] > 0.15 {
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                x_min = x_min.min(x);
                x_max = x_max.max(x);
            }
        }
    }
    if y_min >= y_max || x_min >= x_max {
        return;
    }
    let bh = y_max - y_min + 1;
    let bw = x_max - x_min + 1;
    if bh < 8 || bw < 8 {
        return;
    }

    // Target box height/width is 25%..52% of `s`, preserving donor bbox aspect ratio.
    let frac = 0.25 + 0.27 * lcg_next(&mut seed);
    let max_dim = (s as f32 * frac).round().max(8.0);
    let scale = max_dim / (bh.max(bw) as f32);
    let dst_h = ((bh as f32 * scale).round() as usize).clamp(8, s);
    let dst_w = ((bw as f32 * scale).round() as usize).clamp(8, s);

    // Prefer corners/edges (e.g. inset spokesperson or secondary product) by sampling one of
    // 4 quadrant anchor regions with small random jitter.
    let quad = (lcg_next(&mut seed) * 4.0).floor() as usize % 4;
    let max_y = s.saturating_sub(dst_h);
    let max_x = s.saturating_sub(dst_w);
    let jitter_y = (lcg_next(&mut seed) * (s as f32 * 0.10)).round() as usize;
    let jitter_x = (lcg_next(&mut seed) * (s as f32 * 0.10)).round() as usize;
    let oy = match quad {
        0 | 1 => max_y.saturating_sub(jitter_y), // bottom-left / bottom-right (most common!)
        _ => jitter_y.min(max_y),                // top-left / top-right
    };
    let ox = match quad {
        0 | 2 => max_x.saturating_sub(jitter_x),
        _ => jitter_x.min(max_x),
    };
    let flip_donor = lcg_next(&mut seed) < 0.5;

    for dy in 0..dst_h {
        let sy = y_min + ((dy as f32 + 0.5) * (bh as f32 / dst_h as f32)).floor() as usize;
        let sy = sy.min(y_max);
        let ty = oy + dy;
        for dx in 0..dst_w {
            let rx = if flip_donor { dst_w - 1 - dx } else { dx };
            let sx = x_min + ((rx as f32 + 0.5) * (bw as f32 / dst_w as f32)).floor() as usize;
            let sx = sx.min(x_max);
            let tx = ox + dx;
            let da = donor_alpha[sy * s + sx].clamp(0.0, 1.0);
            if da <= 0.01 {
                continue;
            }
            let dst_idx = ty * s + tx;
            let src_idx = sy * s + sx;
            for c in 0..3 {
                let bg_v = image[c * area + dst_idx];
                let fg_v = donor_img[c * area + src_idx];
                image[c * area + dst_idx] = (fg_v * da + bg_v * (1.0 - da)).clamp(0.0, 1.0);
            }
            let old_a = alpha[dst_idx];
            alpha[dst_idx] = (1.0 - (1.0 - old_a) * (1.0 - da)).clamp(0.0, 1.0);
            if da >= 0.5 {
                mask[dst_idx] = match donor_mask[src_idx] {
                    0 | 255 => 1,
                    id => id,
                };
            }
            if let Some(ref mut mt) = mask_target {
                let old_t = mt[dst_idx];
                mt[dst_idx] = (1.0 - (1.0 - old_t) * (1.0 - da)).clamp(0.0, 1.0);
            }
            if let Some(ref mut at) = alpha_target {
                let old_t = at[dst_idx];
                at[dst_idx] = (1.0 - (1.0 - old_t) * (1.0 - da)).clamp(0.0, 1.0);
            }
        }
    }
}

/// Stamp synthetic high-contrast graphic overlays (colored top/bottom banners, corner logo boxes,
/// and text-like bar patterns) into low-overlap margin regions with `mask = 0, alpha = 0` so the
/// model learns to cleanly suppress promotional poster graphics to `0.000`.
#[allow(clippy::too_many_arguments)]
fn apply_poster_overlays(
    image: &mut [f32],
    mask: &mut [i64],
    alpha: &mut [f32],
    mut mask_target: Option<&mut [f32]>,
    mut alpha_target: Option<&mut [f32]>,
    s: usize,
    mut seed: u64,
) {
    if s < 32 || lcg_next(&mut seed) >= 0.35 {
        return;
    }
    let area = s * s;
    let total_fg = alpha.iter().filter(|&&a| a > 0.2).count().max(1) as f32;
    let palette: [[f32; 3]; 6] = [
        [0.85, 0.12, 0.12], // promo red
        [0.92, 0.45, 0.08], // promo orange
        [0.10, 0.25, 0.72], // badge blue
        [0.42, 0.12, 0.65], // badge purple
        [0.08, 0.08, 0.10], // bold black
        [0.96, 0.96, 0.96], // solid white
    ];

    let mut stamp_rect = |y0: usize,
                          y1: usize,
                          x0: usize,
                          x1: usize,
                          rgb: [f32; 3],
                          max_fg_frac: f32,
                          fg_only_bg: bool|
     -> bool {
        let (y0, y1) = (y0.min(s), y1.min(s));
        let (x0, x1) = (x0.min(s), x1.min(s));
        if y0 >= y1 || x0 >= x1 {
            return false;
        }
        if !fg_only_bg {
            let mut overlap = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    if alpha[y * s + x] > 0.2 {
                        overlap += 1;
                    }
                }
            }
            if (overlap as f32 / total_fg) > max_fg_frac {
                return false;
            }
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * s + x;
                if fg_only_bg && alpha[idx] > 0.05 {
                    continue;
                }
                for (c, &val) in rgb.iter().enumerate() {
                    image[c * area + idx] = val;
                }
                mask[idx] = 0;
                alpha[idx] = 0.0;
                if let Some(ref mut mt) = mask_target {
                    mt[idx] = 0.0;
                }
                if let Some(ref mut at) = alpha_target {
                    at[idx] = 0.0;
                }
            }
        }
        true
    };

    // 1. Top or bottom promotional banner strip (p = 0.65)
    if lcg_next(&mut seed) < 0.65 {
        let bh = ((0.08 + 0.10 * lcg_next(&mut seed)) * s as f32).round() as usize;
        let bottom = lcg_next(&mut seed) < 0.55;
        let (y0, y1) = if bottom {
            (s.saturating_sub(bh), s)
        } else {
            (0, bh)
        };
        let col = palette[(lcg_next(&mut seed) * palette.len() as f32) as usize % palette.len()];
        let fg_only_bg = lcg_next(&mut seed) < 0.5;
        if stamp_rect(y0, y1, 0, s, col, 0.12, fg_only_bg) {
            // Add high-contrast simulated text blocks inside the banner.
            let txt_col = if col[0] + col[1] + col[2] > 1.5 {
                [0.06, 0.06, 0.08]
            } else {
                [0.97, 0.97, 0.97]
            };
            let blocks = 3 + ((lcg_next(&mut seed) * 5.0) as usize);
            let row_h = (bh / 3).max(4);
            let ty0 = y0 + (bh.saturating_sub(row_h)) / 2;
            let step = (s / blocks.max(1)).max(8);
            for k in 0..blocks {
                let bx0 = k * step + step / 6;
                let bx1 = (bx0 + step * 2 / 3).min(s);
                stamp_rect(ty0, ty0 + row_h, bx0, bx1, txt_col, 1.0, fg_only_bg);
            }
        }
    }

    // 2. Corner logo / pill badge (p = 0.75)
    if lcg_next(&mut seed) < 0.75 {
        let bw = ((0.10 + 0.14 * lcg_next(&mut seed)) * s as f32).round() as usize;
        let bh = ((0.07 + 0.10 * lcg_next(&mut seed)) * s as f32).round() as usize;
        let pad = (s / 32).max(2);
        let right = lcg_next(&mut seed) < 0.5;
        let x0 = if right {
            s.saturating_sub(bw + pad)
        } else {
            pad
        };
        let y0 = pad;
        let col = palette[(lcg_next(&mut seed) * palette.len() as f32) as usize % palette.len()];
        if stamp_rect(y0, y0 + bh, x0, x0 + bw, col, 0.08, true) {
            let inner = if col[0] + col[1] + col[2] > 1.5 {
                [0.05, 0.05, 0.05]
            } else {
                [0.98, 0.98, 0.98]
            };
            let m = (bh / 4).max(2);
            stamp_rect(
                y0 + m,
                y0 + bh.saturating_sub(m),
                x0 + m,
                x0 + bw.saturating_sub(m),
                inner,
                1.0,
                true,
            );
        }
    }

    // 3. Simulated bold text line in top background margin (p = 0.65)
    if lcg_next(&mut seed) < 0.65 {
        let margin_h = (s / 5).max(8);
        let glyph_h = (margin_h / 3).max(4);
        let ty0 = ((lcg_next(&mut seed) * (margin_h.saturating_sub(glyph_h) as f32)) as usize)
            .min(s.saturating_sub(glyph_h));
        let col = if lcg_next(&mut seed) < 0.7 {
            [0.05, 0.05, 0.06]
        } else {
            [0.85, 0.10, 0.10]
        };
        let count = 4 + ((lcg_next(&mut seed) * 6.0) as usize);
        let start_x = ((0.05 + 0.35 * lcg_next(&mut seed)) * s as f32) as usize;
        let span = ((0.40 + 0.45 * lcg_next(&mut seed)) * s as f32) as usize;
        let step = (span / count.max(1)).max(4);
        for k in 0..count {
            let gx0 = start_x + k * step;
            let gx1 = (gx0 + (step * 3 / 4).max(2)).min(s);
            stamp_rect(ty0, ty0 + glyph_h, gx0, gx1, col, 1.0, true);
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
            poster_aug: false,
            copypaste_prob: 0.0,
            donor_pool: Vec::new(),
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
            poster_aug: false,
            copypaste_prob: 0.0,
            donor_pool: Vec::new(),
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

    #[test]
    fn poster_overlays_and_copypaste_keep_targets_consistent() {
        let s = 64;
        let area = s * s;
        let mut img = vec![0.9f32; 3 * area];
        let mut mask = vec![0i64; area];
        let mut alpha = vec![0.0f32; area];
        let mut mt = vec![0.0f32; area];
        let mut at = vec![0.0f32; area];
        // Centered primary subject box
        for y in 20..44 {
            for x in 20..44 {
                mask[y * s + x] = 1;
                alpha[y * s + x] = 1.0;
                mt[y * s + x] = 1.0;
                at[y * s + x] = 1.0;
            }
        }
        let fg_before: usize = mask.iter().filter(|&&v| v == 1).count();

        // Donor foreground block (class id 3 to also verify multi-class id preservation).
        let donor_img = vec![0.2f32; 3 * area];
        let mut donor_mask = vec![0i64; area];
        let mut donor_alpha = vec![0.0f32; area];
        for y in 10..30 {
            for x in 10..30 {
                donor_mask[y * s + x] = 3;
                donor_alpha[y * s + x] = 1.0;
            }
        }
        paste_secondary_subject(
            &mut img,
            &mut mask,
            &mut alpha,
            Some(&mut mt),
            Some(&mut at),
            &donor_img,
            &donor_mask,
            &donor_alpha,
            s,
            12345,
        );
        let fg_after_cp: usize = mask.iter().filter(|&&v| v > 0).count();
        let pasted_class3: usize = mask.iter().filter(|&&v| v == 3).count();
        assert!(
            fg_after_cp > fg_before && pasted_class3 > 0,
            "copy-paste must expand foreground union and preserve donor class id: {fg_after_cp} vs {fg_before}, class3={pasted_class3}"
        );
        for idx in 0..area {
            assert!(
                (alpha[idx] - at[idx]).abs() < 1e-5,
                "teacher alpha target must stay synchronized with pasted foreground"
            );
        }

        // Apply poster overlays across multiple seeds and verify stamped overlays never turn FG>0.
        for seed in 1u64..20 {
            let mut img2 = img.clone();
            let mut mask2 = mask.clone();
            let mut alpha2 = alpha.clone();
            let mut mt2 = mt.clone();
            let mut at2 = at.clone();
            apply_poster_overlays(
                &mut img2,
                &mut mask2,
                &mut alpha2,
                Some(&mut mt2),
                Some(&mut at2),
                s,
                seed * 997,
            );
            let fg_after_overlay: usize = mask2.iter().filter(|&&v| v > 0).count();
            assert!(
                fg_after_overlay <= fg_after_cp,
                "poster overlays are strictly negative (background) and must never add FG"
            );
            for idx in 0..area {
                if mask2[idx] == 0 {
                    assert!(alpha2[idx] < 0.5 && at2[idx] < 0.5);
                }
            }
        }
    }
}
