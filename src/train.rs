//! Burn training loop (cascade + multi-scale matte + prediction-gated edge supervision,
//! differential backbone LR, AdamW) and single-pass split evaluator.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, activation};

use crate::config::MiniConfig;
use crate::data::PairDataset;
use crate::loss::{
    alpha_loss_weighted, bg_clean_loss, bg_clean_ref, boundary_edge_loss, boundary_weight,
    cascade_loss, distill_loss_gated, fine_structure_weight, image_edge_map, multiscale_alpha_loss,
};
use crate::memory::ProtoBank;
use crate::model::{ForwardOpts, VisiHueMini};
use crate::progress::{Dashboard, Msg};

#[derive(Debug, Clone)]
pub struct TrainArgs {
    pub data: PathBuf,
    pub out: PathBuf,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f64,
    pub cfg: MiniConfig,
    pub bank: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub limit: Option<usize>,
    pub val_frac: f64,
    /// Run validation every N epochs; 0 skips validation in the loop.
    pub val_every: usize,
    /// Warm start from a saved run directory instead of fresh initialisation.
    pub init: Option<PathBuf>,
    pub mask_targets: Option<PathBuf>,
    pub alpha_targets: Option<PathBuf>,
    pub distill_weight: f32,
    pub band_weight: f32,
    /// Weight kept for teacher pixels that contradict the ground-truth mask (1 trusts them fully).
    pub teacher_reliability: f32,
    pub alpha_iou_weight: f32,
    pub alpha_ssim_weight: f32,
    pub ssim_radius: usize,
    /// Abort when a step loss exceeds this (0 disables threshold guard; non-finite always aborts).
    pub loss_guard: f32,
    pub binary_mask: bool,
    pub tui: bool,
    pub source_cap: usize,
    pub aux_sources: Vec<String>,
    pub warmup_steps: usize,
    pub lr_min_factor: f32,
    pub boundary_band: usize,
    pub boundary_gain: f32,
    /// Learning-rate multiplier for unfrozen backbone blocks (BiRefNet-V2 uses 0.05).
    pub backbone_lr_scale: f32,
    /// Weight of prediction-gated image-edge supervision (0 disables).
    pub edge_weight: f32,
    /// Weight of pure-background ghost-suppression loss (0 disables).
    pub bg_clean_weight: f32,
    /// Enable synchronized training data augmentation (flip, random crop, mild RGB jitter).
    pub augment: bool,
    /// Enable synthetic poster-overlay negative augmentation when `--augment` is set.
    pub poster_aug: bool,
    /// Probability of pasting a resized secondary foreground object from the training split.
    pub copypaste_prob: f32,
}

/// Metrics accumulated in a single forward pass over an evaluation split.
#[derive(Debug, Clone)]
pub struct EvalMetrics {
    pub miou: f32,
    pub fg_iou: f32,
    pub per_source_fg: BTreeMap<String, (f32, usize)>,
    pub alpha_mae: f32,
    pub soft_reference: bool,
}

/// Refuse to train into a directory that still holds another run's checkpoints (unless warm-starting in place).
fn check_directory_is_fresh(args: &TrainArgs) -> Result<(), String> {
    let warm_start_here = args
        .init
        .as_ref()
        .and_then(|dir| dir.canonicalize().ok())
        .zip(args.out.canonicalize().ok())
        .is_some_and(|(init, out)| init == out);
    if warm_start_here {
        return Ok(());
    }
    for entry in fs::read_dir(&args.out).map_err(|e| format!("read {}: {e}", args.out.display()))? {
        let entry = entry.map_err(|e| format!("read {} entry: {e}", args.out.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let foreign = name == "best.bpk"
            || name == "model.bpk"
            || (name.starts_with("epoch-") && name.ends_with(".bpk"));
        if foreign {
            return Err(format!(
                "{} already holds checkpoints from another run ({}); train into a fresh --out, or pass --init pointing at this same directory to warm start in place",
                args.out.display(),
                name
            ));
        }
    }
    Ok(())
}

pub fn run(args: &TrainArgs) -> Result<(), String> {
    fs::create_dir_all(&args.out).map_err(|e| format!("create {}: {e}", args.out.display()))?;
    check_directory_is_fresh(args)?;
    fs::write(
        args.out.join("train_args.txt"),
        [
            format!(
                "lr={} epochs={} batch={} val_frac={} val_every={} limit={:?} loss_guard={}",
                args.lr,
                args.epochs,
                args.batch,
                args.val_frac,
                args.val_every,
                args.limit,
                args.loss_guard,
            ),
            format!(
                "boundary_band={} boundary_gain={} alpha_iou_weight={} alpha_ssim_weight={} ssim_radius={}",
                args.boundary_band,
                args.boundary_gain,
                args.alpha_iou_weight,
                args.alpha_ssim_weight,
                args.ssim_radius,
            ),
            format!(
                "distill_weight={} band_weight={} teacher_reliability={} binary_mask={}",
                args.distill_weight, args.band_weight, args.teacher_reliability, args.binary_mask,
            ),
            format!(
                "unfreeze_blocks={} warmup_steps={} lr_min_factor={} backbone_lr_scale={} edge_weight={} bg_clean_weight={} augment={} poster_aug={} copypaste_prob={} spatial_prior={} half_head_bias={} clean_gate={} global_context={} slots_per_class={}",
                args.cfg.unfreeze_blocks,
                args.warmup_steps,
                args.lr_min_factor,
                args.backbone_lr_scale,
                args.edge_weight,
                args.bg_clean_weight,
                args.augment,
                args.poster_aug,
                args.copypaste_prob,
                args.cfg.spatial_prior,
                args.cfg.half_head_bias,
                args.cfg.clean_gate,
                args.cfg.global_context,
                args.cfg.slots_per_class,
            ),
            format!(
                "source_cap={} aux_sources={:?}",
                args.source_cap, args.aux_sources,
            ),
            format!(
                "bank={:?} weights={:?} git_sha={}",
                args.bank,
                args.weights,
                std::env::var("VH_GIT_SHA").unwrap_or_else(|_| "unknown".to_string()),
            ),
            format!(
                "data={:?} init={:?} mask_targets={:?} alpha_targets={:?}",
                args.data, args.init, args.mask_targets, args.alpha_targets,
            ),
        ]
        .join("\n")
            + "\n",
    )
    .map_err(|e| format!("write train_args: {e}"))?;

    let cfg = &args.cfg;
    fs::write(
        args.out.join("config.json"),
        serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write config: {e}"))?;

    let base = Device::default();
    let device = Device::autodiff(base.clone());
    let mut dataset = PairDataset::scan(&args.data, cfg.img_size)?
        .with_targets(args.mask_targets.clone(), args.alpha_targets.clone())
        .with_binary_mask(args.binary_mask)
        .with_augment(args.augment)
        .with_poster_aug(args.poster_aug);
    let (mask_dir, alpha_dir) = dataset.target_dirs();
    if mask_dir.is_some() || alpha_dir.is_some() {
        println!(
            "distillation: mask targets {:?}, alpha targets {:?}, weight {} band x{}",
            args.mask_targets, args.alpha_targets, args.distill_weight, args.band_weight
        );
    }
    let limit = args.limit.unwrap_or(dataset.len()).min(dataset.len());
    let (mut train_idx, mut val_idx) = dataset.split_stratified(args.val_frac);
    train_idx.retain(|&i| i < limit);
    val_idx.retain(|&i| i < limit);
    if train_idx.is_empty() {
        return Err("training split is empty".into());
    }
    if (args.poster_aug || args.copypaste_prob > 0.0) && !args.augment {
        return Err("--poster-aug and --copypaste-prob require --augment".to_string());
    }
    if args.copypaste_prob > 0.0 {
        dataset = dataset.with_copypaste(args.copypaste_prob, train_idx.clone());
    }
    let val_every = if args.val_every > 0 && val_idx.is_empty() {
        println!(
            "no validation images at val_frac {} limit {:?}: skipping validation, score the run with eval",
            args.val_frac, args.limit
        );
        0
    } else {
        args.val_every
    };
    println!(
        "dataset: {} pairs (train {}, val {}) at {}x{}",
        limit,
        train_idx.len(),
        val_idx.len(),
        cfg.img_size,
        cfg.img_size
    );

    let bank = match &args.bank {
        Some(path) => {
            let bank = ProtoBank::load(path, &base)?;
            println!("memory bank: {} rows", bank.proto.dims()[0]);
            Some(bank)
        }
        None => None,
    };

    let mut model = match &args.init {
        Some(dir) => {
            println!("warm start: {}", dir.display());
            load_model_for_init(&dir.join("model"), cfg, &device)?
        }
        None => VisiHueMini::from_weights(cfg, &device, args.weights.as_deref())?,
    };
    let mut optim = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let mut bb_optim = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let opts = ForwardOpts {
        loops: cfg.loops,
        adaptive: false,
    };

    let dashboard = Dashboard::start(args.tui);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_epoch = 0usize;
    let mut val_attempts = 0usize;

    for epoch in 0..args.epochs {
        let mut epoch_loss = 0.0f32;
        let mut batches = 0usize;
        let order = dataset.epoch_indices(
            &train_idx,
            &args.aux_sources,
            args.source_cap,
            epoch as u64 + 1,
        );
        let total_batches = order.len().div_ceil(args.batch.max(1));

        for chunk in order.chunks(args.batch) {
            let aug_seed = ((epoch as u64 + 1) << 32) ^ (batches as u64 + 1);
            let batch = dataset.batch_with_seed(chunk, Some(aug_seed), &device)?;
            let batch_image = batch.image.clone();
            let out = model.forward(batch.image, cfg, bank.as_ref(), &opts);

            let band = (args.boundary_gain > 0.0).then(|| {
                boundary_weight(
                    batch.mask.clone(),
                    1,
                    args.boundary_band,
                    args.boundary_gain,
                )
            });
            let mask_loss = cascade_loss(&out.step_masks, batch.mask.clone(), 255, band);
            let alpha_target = batch.alpha.clone();
            let alpha_weight = (args.boundary_gain > 0.0).then(|| {
                fine_structure_weight(&alpha_target, args.boundary_band, args.boundary_gain)
            });
            let alpha_term = alpha_loss_weighted(
                out.alpha.clone(),
                alpha_target.clone(),
                alpha_weight,
                args.alpha_iou_weight,
                args.alpha_ssim_weight,
                args.ssim_radius,
            );
            let aux_alpha_term =
                multiscale_alpha_loss(&out.aux_alphas, &alpha_target, args.alpha_iou_weight) * 0.5;
            let edge_term = (args.edge_weight > 0.0).then(|| {
                let edges = image_edge_map(batch_image);
                boundary_edge_loss(&out.edge_logits, &alpha_target, &edges) * args.edge_weight
            });
            let bg_clean_term = (args.bg_clean_weight > 0.0).then(|| {
                let clean_ref = bg_clean_ref(alpha_target.clone(), batch.alpha_target.as_ref());
                bg_clean_loss(out.alpha.clone(), clean_ref) * args.bg_clean_weight
            });

            let mut loss = mask_loss.clone() + alpha_term.clone() + aux_alpha_term.clone();
            if let Some(et) = &edge_term {
                loss = loss + et.clone();
            }
            if let Some(bg) = &bg_clean_term {
                loss = loss + bg.clone();
            }

            let hard = Some(batch.alpha.clone());
            let mut distill_term: Option<burn::tensor::Tensor<1>> = None;
            if let Some(teacher) = batch.mask_target {
                let fg = if cfg.num_classes == 2 {
                    out.mask.clone().narrow(1, 1, 1) - out.mask.clone().narrow(1, 0, 1)
                } else {
                    out.mask.clone().narrow(1, 1, 1)
                };
                let d = distill_loss_gated(
                    fg,
                    teacher,
                    args.band_weight,
                    &hard,
                    args.teacher_reliability,
                ) * args.distill_weight;
                loss = loss + d.clone();
                distill_term = Some(d);
            }
            if let Some(teacher) = batch.alpha_target {
                let d = distill_loss_gated(
                    out.alpha.clone(),
                    teacher,
                    args.band_weight,
                    &hard,
                    args.teacher_reliability,
                ) * args.distill_weight;
                loss = loss + d.clone();
                distill_term = Some(match distill_term {
                    Some(prev) => prev + d,
                    None => d,
                });
            }

            let loss_value = loss.clone().into_scalar::<f32>();
            let guard_hit = args.loss_guard > 0.0 && loss_value > args.loss_guard;
            if !loss_value.is_finite() || guard_hit {
                let mask_part = mask_loss.into_scalar::<f32>();
                let alpha_part = alpha_term.into_scalar::<f32>();
                let aux_part = aux_alpha_term.into_scalar::<f32>();
                let edge_part = edge_term.map(|t| t.into_scalar::<f32>()).unwrap_or(0.0);
                let bg_part = bg_clean_term.map(|t| t.into_scalar::<f32>()).unwrap_or(0.0);
                let distill_part = distill_term.map(|t| t.into_scalar::<f32>()).unwrap_or(0.0);
                return Err(format!(
                    "loss {loss_value:.4} rejected at epoch {epoch} batch {}: mask {mask_part:.4} matte {alpha_part:.4} aux {aux_part:.4} edge {edge_part:.4} bg {bg_part:.4} distill {distill_part:.4} (guard {})",
                    batches + 1,
                    args.loss_guard
                ));
            }

            let mut raw_grads = loss.backward();
            let step_index = epoch * total_batches + batches;
            let lr = lr_at(
                step_index,
                args.epochs * total_batches,
                args.lr,
                args.lr_min_factor,
                args.warmup_steps,
            );
            if cfg.unfreeze_blocks > 0 && (args.backbone_lr_scale - 1.0).abs() > 1e-6 {
                let bb_grads = GradientsParams::from_module(&mut raw_grads, &model.backbone);
                let rest_grads = GradientsParams::from_module(&mut raw_grads, &model);
                if !bb_grads.is_empty() {
                    let bb_lr = lr * f64::from(args.backbone_lr_scale);
                    model.backbone = bb_optim.step(
                        burn::optim::LearningRate::from(bb_lr),
                        model.backbone,
                        bb_grads,
                    );
                }
                model = optim.step(burn::optim::LearningRate::from(lr), model, rest_grads);
            } else {
                let grads = GradientsParams::from_grads(raw_grads, &model);
                model = optim.step(burn::optim::LearningRate::from(lr), model, grads);
            }

            epoch_loss += loss_value;
            batches += 1;
            match &dashboard {
                Some(board) => board.send(Msg::Batch {
                    epoch,
                    epochs: args.epochs,
                    batch: batches,
                    batches: total_batches,
                    loss: loss_value,
                }),
                None => println!(
                    "epoch {epoch} batch {batches} loss {loss_value:.4} steps {}",
                    out.exec_steps
                ),
            }
        }

        let mean_loss = epoch_loss / batches.max(1) as f32;
        let path = args.out.join(format!("epoch-{epoch}"));
        model
            .clone()
            .save_file(&path)
            .map_err(|e| format!("save {}: {e}", path.display()))?;
        println!("saved {}", path.display());

        if val_every == 0 || epoch % val_every != 0 {
            println!(
                "epoch {epoch} mean loss {mean_loss:.4} (validation skipped, checkpoint saved)"
            );
            continue;
        }
        val_attempts += 1;
        let metrics = match evaluate_split(&model, &dataset, &val_idx, cfg, bank.as_ref(), &device)
        {
            Ok(m) => m,
            Err(e) => {
                println!("  val failed for epoch {epoch}: {e}");
                if let Some(board) = &dashboard {
                    board.log(format!("val failed: {e}"));
                }
                continue;
            }
        };
        for (source, (score, count)) in &metrics.per_source_fg {
            println!("  val fgIoU[{source}] {score:.4} over {count} images");
        }
        let fg = if metrics.per_source_fg.is_empty() {
            metrics.fg_iou
        } else {
            metrics.per_source_fg.values().map(|(s, _)| *s).sum::<f32>()
                / metrics.per_source_fg.len() as f32
        };
        let score = if metrics.soft_reference {
            0.5 * fg + 0.5 * (1.0 - metrics.alpha_mae)
        } else {
            fg
        };
        let reference = if metrics.soft_reference {
            "teacher"
        } else {
            "hard mask"
        };
        match &dashboard {
            Some(board) => board.send(Msg::Epoch {
                epoch,
                mean_loss,
                miou: metrics.miou,
                fg_iou: fg,
            }),
            None => println!(
                "epoch {epoch} mean loss {mean_loss:.4} | val mIoU {:.4} fgIoU {fg:.4} alphaMAE {:.4} vs {reference} score {score:.4}",
                metrics.miou, metrics.alpha_mae
            ),
        }
        if score > best_score {
            best_score = score;
            best_epoch = epoch;
            let best = args.out.join("best");
            model
                .clone()
                .save_file(&best)
                .map_err(|e| format!("save {}: {e}", best.display()))?;
        }
    }

    let path = args.out.join("model.bpk");
    let source = if args.out.join("best.bpk").exists() && best_score.is_finite() {
        args.out.join("best.bpk")
    } else {
        (0..args.epochs)
            .map(|e| args.out.join(format!("epoch-{e}.bpk")))
            .rfind(|p| p.exists())
            .ok_or_else(|| "no checkpoint was written".to_string())?
    };
    fs::copy(&source, &path)
        .map_err(|e| format!("copy {} -> {}: {e}", source.display(), path.display()))?;
    if !best_score.is_finite() && val_attempts == 0 {
        println!("no validation ran: keeping the last epoch as model");
    } else if !best_score.is_finite() {
        println!(
            "no validation scored in {} attempt(s), see the failures above: keeping the last epoch as model",
            val_attempts
        );
    } else {
        println!("selected epoch {best_epoch} (val score {best_score:.4}) as model");
    }
    println!("saved {}", path.display());
    if let Some(board) = dashboard {
        board.log(format!("saved {}", path.display()));
        board.finish();
    }
    Ok(())
}

/// Single-pass evaluation: runs one forward per image to compute mIoU, pooled & per-source fgIoU,
/// and alpha MAE simultaneously (3x faster and lower memory than separate evaluation passes).
pub fn evaluate_split(
    model: &VisiHueMini,
    dataset: &PairDataset,
    idx: &[usize],
    cfg: &MiniConfig,
    bank: Option<&ProtoBank>,
    device: &Device,
) -> Result<EvalMetrics, String> {
    if idx.is_empty() {
        return Ok(EvalMetrics {
            miou: 0.0,
            fg_iou: 0.0,
            per_source_fg: BTreeMap::new(),
            alpha_mae: 0.0,
            soft_reference: false,
        });
    }
    let opts = ForwardOpts {
        loops: cfg.loops,
        adaptive: false,
    };
    let c = cfg.num_classes;
    let mut inter = vec![0.0f32; c];
    let mut union = vec![0.0f32; c];
    let mut src_acc: BTreeMap<String, (f32, f32, usize)> = BTreeMap::new();
    let mut mae_total = 0.0f32;
    let mut soft_reference = false;
    let model = model.clone().valid();

    for &i in idx {
        let batch = dataset.batch(&[i], device)?;
        let out = model.forward(batch.image, cfg, bank, &opts);
        let truth = batch.mask;
        let [b, h, w] = truth.dims();
        let pred = out.mask.argmax(1).reshape([b, h, w]);
        let valid = truth.clone().lower_elem(c as i64).float();

        let mut img_fg_hit = 0.0f32;
        let mut img_fg_union = 0.0f32;
        for cls in 0..c {
            let p = pred.clone().equal_elem(cls as i64).float() * valid.clone();
            let t = truth.clone().equal_elem(cls as i64).float() * valid.clone();
            let hit = (p.clone() * t.clone())
                .sum()
                .reshape([1])
                .into_scalar::<f32>();
            let pred_n = p.sum().reshape([1]).into_scalar::<f32>();
            let truth_n = t.sum().reshape([1]).into_scalar::<f32>();
            let seen = pred_n + truth_n - hit;
            inter[cls] += hit;
            union[cls] += seen;
            if cls == 1 {
                img_fg_hit = hit;
                img_fg_union = seen;
            }
        }
        let entry = src_acc.entry(dataset.source_of(i)).or_insert((0.0, 0.0, 0));
        entry.0 += img_fg_hit;
        entry.1 += img_fg_union;
        entry.2 += 1;

        let pred_alpha = activation::sigmoid(out.alpha);
        let reference = match &batch.alpha_target {
            Some(teacher) => {
                soft_reference = true;
                teacher.clone()
            }
            None => batch.alpha,
        };
        let (pred_values, ref_values) = (read_plane(pred_alpha)?, read_plane(reference)?);
        mae_total += pred_values
            .iter()
            .zip(&ref_values)
            .map(|(p, r)| (p - r).abs())
            .sum::<f32>()
            / pred_values.len().max(1) as f32;
    }

    let ious: Vec<f32> = (0..c)
        .filter(|&cls| union[cls] > 0.0)
        .map(|cls| inter[cls] / union[cls])
        .collect();
    let miou = ious.iter().sum::<f32>() / ious.len().max(1) as f32;
    let fg_iou = if c > 1 {
        inter[1] / union[1].max(1.0)
    } else {
        0.0
    };
    let per_source_fg = src_acc
        .into_iter()
        .map(|(k, (h, u, n))| (k, (h / u.max(1.0), n)))
        .collect();
    Ok(EvalMetrics {
        miou,
        fg_iou,
        per_source_fg,
        alpha_mae: mae_total / idx.len() as f32,
        soft_reference,
    })
}

pub fn load_model(path: &Path, cfg: &MiniConfig, device: &Device) -> VisiHueMini {
    VisiHueMini::from_weights(cfg, device, None)
        .expect("random init cannot fail")
        .load_file(path)
}

pub fn load_model_for_init(
    path: &Path,
    cfg: &MiniConfig,
    device: &Device,
) -> Result<VisiHueMini, String> {
    use burn::store::{BurnpackStore, ModuleSnapshot};

    let mut model = VisiHueMini::from_weights(cfg, device, None)?;
    let mut store = BurnpackStore::from_file(path).allow_partial(true);
    let result = model
        .load_from(&mut store)
        .map_err(|e| format!("load {}: {e:?}", path.display()))?;
    if !result.missing.is_empty() {
        println!(
            "warm start: {} tensors missing from the checkpoint keep their random init ({:?}...)",
            result.missing.len(),
            &result.missing[..result.missing.len().min(4)]
        );
    }
    Ok(model)
}

pub fn cfg_from_dir(dir: &Path) -> Result<MiniConfig, String> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let cfg: MiniConfig =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    cfg.validate()
        .map_err(|e| format!("{}: invalid config: {e}", path.display()))?;
    Ok(cfg)
}

fn lr_at(step: usize, total: usize, base: f64, min_factor: f32, warmup: usize) -> f64 {
    let min_factor = f64::from(min_factor);
    let floor = base * min_factor;
    if warmup > 0 && step < warmup {
        return floor + (base - floor) * (step as f64 / warmup as f64);
    }
    let span = total.saturating_sub(warmup).max(1);
    let progress = ((step.saturating_sub(warmup)) as f64 / span as f64).clamp(0.0, 1.0);
    floor + 0.5 * (base - floor) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn read_plane(plane: burn::tensor::Tensor<4>) -> Result<Vec<f32>, String> {
    plane
        .try_into_data()
        .map_err(|e| format!("plane readback: {e}"))?
        .try_to_vec::<f32>()
        .map_err(|e| format!("plane readback: {e:?}"))
}

#[cfg(test)]
mod lr_tests {
    use super::lr_at;

    #[test]
    fn warmup_then_cosine_decays_to_the_floor() {
        let base = 1e-4;
        let total = 1000;
        let warmup = 100;
        let floor = 1e-4 * 0.05;
        assert!((lr_at(0, total, base, 0.05, warmup) - floor).abs() < 1e-9);
        assert!((lr_at(warmup, total, base, 0.05, warmup) - base).abs() < 1e-9);
        let mid = lr_at(total / 2, total, base, 0.05, warmup);
        assert!(mid < base && mid > floor);
        assert!((lr_at(total, total, base, 0.05, warmup) - floor).abs() < 1e-9);
    }
}
