//! visihue-mini CLI: train / eval / bank / convert / export / infer.

use std::path::PathBuf;

#[cfg(feature = "pytorch")]
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use clap::{Args, Parser, Subcommand};

use visihue_mini::bank;
use visihue_mini::config::{BackboneSize, MiniConfig};
use visihue_mini::data::{PairDataset, load_image};
use visihue_mini::memory::ProtoBank;
use visihue_mini::model::ForwardOpts;
use visihue_mini::train::{self, TrainArgs};

#[derive(Parser)]
#[command(
    name = "visihue-mini",
    about = "Looped DINOv3 + 5-scale BiRef matting on Burn"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train on root/{images,masks[,alphas]}
    Train(Box<TrainCli>),
    /// Evaluate mIoU, fgIoU and alpha MAE on the validation split.
    Eval {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        val_frac: f64,
        #[arg(long)]
        bank: Option<PathBuf>,
        /// Read masks as binary (threshold 127) instead of class ids.
        #[arg(long)]
        binary_mask: bool,
        /// Teacher alpha planes; alpha MAE is reported against them instead of the hard mask.
        #[arg(long)]
        alpha_targets: Option<PathBuf>,
    },
    /// Build the prototype memory bank from a labelled folder.
    Bank {
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "vit-s")]
        backbone: String,
        #[arg(long, default_value_t = 512)]
        size: usize,
        #[arg(long, default_value_t = 21)]
        num_classes: usize,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Write a run directory from Meta DINOv3 weights (needs --features pytorch).
    Convert {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "vit-s")]
        backbone: String,
        #[arg(long, default_value_t = 512)]
        size: usize,
        #[arg(long, default_value_t = 21)]
        num_classes: usize,
    },
    /// Export the inference graph to ONNX (needs --features onnx).
    Export {
        /// Run directory written by train; omit to export freshly initialised weights.
        #[arg(long)]
        ckpt: Option<PathBuf>,
        #[arg(long, default_value = "runs/model.onnx")]
        out: PathBuf,
        #[arg(long, default_value = "vit-s")]
        backbone: String,
        #[arg(long, default_value_t = 512)]
        size: usize,
        #[arg(long, default_value_t = 21)]
        num_classes: usize,
        /// Loop count baked into the graph.
        #[arg(long)]
        loops: Option<usize>,
        /// Enable the CNN SpatialPriorEncoder when exporting freshly initialised weights.
        #[arg(long)]
        spatial_prior: bool,
        /// Enable half-head global-view mask_bias when exporting freshly initialised weights.
        #[arg(long)]
        half_head_bias: bool,
        /// Enable semantic-dominant ConvSgg & bidirectional BoundaryRef when exporting fresh weights.
        #[arg(long)]
        clean_gate: bool,
        /// Enable S/32 GAP + d=6 global context in AsppSqueeze when exporting fresh weights.
        #[arg(long)]
        global_context: bool,
        /// Number of decoupled query slots per class when exporting fresh weights (0/1 = legacy).
        #[arg(long, default_value_t = 0)]
        slots_per_class: usize,
        /// Also write Burn's own outputs next to the graph, for scripts/check_onnx.py.
        #[arg(long)]
        check: bool,
    },
    /// Alpha matte for one image.
    Infer {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        loops: Option<usize>,
        #[arg(long)]
        adaptive: bool,
        #[arg(long)]
        bank: Option<PathBuf>,
    },
}

#[derive(Args)]
struct TrainCli {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 4)]
    epochs: usize,
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long, default_value_t = 1e-4)]
    lr: f64,
    #[arg(long, default_value = "vit-s")]
    backbone: String,
    #[arg(long, default_value_t = 512)]
    size: usize,
    #[arg(long, default_value_t = 21)]
    num_classes: usize,
    /// Side of the coarse mask grid inside the looped decoder before 5-scale refinement.
    #[arg(long, default_value_t = 64)]
    mask_grid: usize,
    #[arg(long, default_value_t = 4)]
    loops: usize,
    #[arg(long, default_value_t = 0.1)]
    val_frac: f64,
    /// Validate every N epochs; 0 skips validation in the training loop.
    #[arg(long, default_value_t = 1)]
    val_every: usize,
    #[arg(long)]
    bank: Option<PathBuf>,
    #[arg(long)]
    weights: Option<PathBuf>,
    #[arg(long)]
    init: Option<PathBuf>,
    #[arg(long)]
    mask_targets: Option<PathBuf>,
    #[arg(long)]
    alpha_targets: Option<PathBuf>,
    #[arg(long, default_value_t = 0.5)]
    distill_weight: f32,
    #[arg(long, default_value_t = 4.0)]
    band_weight: f32,
    #[arg(long)]
    binary_mask: bool,
    #[arg(long)]
    tui: bool,
    #[arg(long, default_value_t = 0)]
    source_cap: usize,
    #[arg(long, value_delimiter = ',', default_value = "")]
    aux_sources: Vec<String>,
    #[arg(long, default_value_t = 0)]
    unfreeze_blocks: usize,
    #[arg(long, default_value_t = 200)]
    warmup_steps: usize,
    #[arg(long, default_value_t = 0.05)]
    lr_min_factor: f32,
    /// Disable in-graph ImageNet (LVD-1689M) normalization before the DINOv3 backbone.
    #[arg(long)]
    no_backbone_norm: bool,
    /// Learning-rate multiplier applied to unfrozen backbone blocks (default 0.05).
    #[arg(long, default_value_t = 0.05)]
    backbone_lr_scale: f32,
    /// Weight of ground-truth-gated image-edge supervision (0 disables).
    #[arg(long, default_value_t = 0.5)]
    edge_weight: f32,
    /// Weight of pure-background ghost-suppression loss (0 disables).
    #[arg(long, default_value_t = 0.0)]
    bg_clean_weight: f32,
    /// Enable synchronized training data augmentation (horizontal flip, random crop, RGB jitter).
    #[arg(long)]
    augment: bool,
    /// Stamp synthetic promotional banners/badges/text bars onto margins as background (`--augment`).
    #[arg(long)]
    poster_aug: bool,
    /// Probability of pasting a resized secondary foreground object from the training split (requires `--augment`).
    #[arg(long, default_value_t = 0.0)]
    copypaste_prob: f32,
    /// Attach the bottom-up CNN SpatialPriorEncoder with zero-init residual injection into S/8..S.
    #[arg(long)]
    spatial_prior: bool,
    /// Apply mask-guided attention bias to only half the cross-attention heads (keeps half global).
    #[arg(long)]
    half_head_bias: bool,
    /// Use semantic-dominant ConvSgg gating and bidirectional BoundaryRef modulation.
    #[arg(long)]
    clean_gate: bool,
    /// Add GAP + d=6 global context branches to S/32 AsppSqueeze.
    #[arg(long)]
    global_context: bool,
    /// Decoupled latent query slots per class in LoopedDecoder (0 or 1 = legacy single query).
    #[arg(long, default_value_t = 0)]
    slots_per_class: usize,
    #[arg(long, default_value_t = 1.0)]
    teacher_reliability: f32,
    #[arg(long, default_value_t = 50.0)]
    loss_guard: f32,
    #[arg(long, default_value_t = 1.0)]
    alpha_iou_weight: f32,
    #[arg(long, default_value_t = 0.3)]
    alpha_ssim_weight: f32,
    #[arg(long, default_value_t = 3)]
    ssim_radius: usize,
    #[arg(long, default_value_t = 3)]
    boundary_band: usize,
    #[arg(long, default_value_t = 2.0)]
    boundary_gain: f32,
    #[arg(long)]
    limit: Option<usize>,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn base_cfg(backbone: &str, size: usize, num_classes: usize) -> Result<MiniConfig, String> {
    let mut cfg = MiniConfig::for_backbone(BackboneSize::parse(backbone)?);
    cfg.img_size = size;
    cfg.num_classes = num_classes;
    Ok(cfg)
}

fn load_bank(path: Option<PathBuf>, device: &Device) -> Result<Option<ProtoBank>, String> {
    match path {
        Some(path) => Ok(Some(ProtoBank::load(&path, device)?)),
        None => Ok(None),
    }
}

fn run() -> Result<(), String> {
    match Cli::parse().cmd {
        Cmd::Train(cli) => {
            let mut cfg = base_cfg(&cli.backbone, cli.size, cli.num_classes)?;
            cfg.unfreeze_blocks = cli.unfreeze_blocks;
            cfg.backbone_norm = !cli.no_backbone_norm;
            cfg.spatial_prior = cli.spatial_prior;
            cfg.half_head_bias = cli.half_head_bias;
            cfg.clean_gate = cli.clean_gate;
            cfg.global_context = cli.global_context;
            cfg.slots_per_class = cli.slots_per_class;
            if cli.mask_grid == 0 {
                return Err("--mask-grid must be greater than 0".to_string());
            }
            if cli.mask_grid > cli.size {
                println!(
                    "note: --mask-grid {} clamped to the {} px input",
                    cli.mask_grid, cli.size
                );
            }
            cfg.mask_grid = cli.mask_grid.min(cli.size);
            cfg.loops = cli.loops;
            cfg.max_loops = cli.loops.max(cfg.max_loops);
            cfg.validate()?;

            for (name, value, max) in [
                ("--distill-weight", cli.distill_weight, 10.0),
                ("--band-weight", cli.band_weight, 100.0),
                ("--teacher-reliability", cli.teacher_reliability, 1.0),
                ("--alpha-iou-weight", cli.alpha_iou_weight, 100.0),
                ("--loss-guard", cli.loss_guard, 1e6),
                ("--alpha-ssim-weight", cli.alpha_ssim_weight, 100.0),
                ("--boundary-gain", cli.boundary_gain, 100.0),
                ("--backbone-lr-scale", cli.backbone_lr_scale, 1.0),
                ("--edge-weight", cli.edge_weight, 100.0),
                ("--bg-clean-weight", cli.bg_clean_weight, 100.0),
                ("--copypaste-prob", cli.copypaste_prob, 1.0),
            ] {
                if !(0.0..=max).contains(&value) {
                    return Err(format!("{name} must be in 0..={max}, got {value}"));
                }
            }
            let ssim_cap = 3.max(32.min(cli.size / 2));
            if cli.ssim_radius > ssim_cap {
                return Err(format!(
                    "--ssim-radius {} exceeds the cap {ssim_cap} for a {} px input",
                    cli.ssim_radius, cli.size
                ));
            }
            if cli.boundary_band > cli.size {
                return Err(format!(
                    "--boundary-band {} exceeds the {} px input",
                    cli.boundary_band, cli.size
                ));
            }

            train::run(&TrainArgs {
                data: cli.data,
                out: cli.out,
                epochs: cli.epochs,
                batch: cli.batch,
                lr: cli.lr,
                cfg,
                bank: cli.bank,
                weights: cli.weights,
                limit: cli.limit,
                val_frac: cli.val_frac,
                val_every: cli.val_every,
                init: cli.init,
                mask_targets: cli.mask_targets,
                alpha_targets: cli.alpha_targets,
                distill_weight: cli.distill_weight,
                band_weight: cli.band_weight,
                teacher_reliability: cli.teacher_reliability,
                alpha_iou_weight: cli.alpha_iou_weight,
                alpha_ssim_weight: cli.alpha_ssim_weight,
                ssim_radius: cli.ssim_radius,
                loss_guard: cli.loss_guard,
                binary_mask: cli.binary_mask,
                tui: cli.tui,
                source_cap: cli.source_cap,
                aux_sources: cli
                    .aux_sources
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect(),
                warmup_steps: cli.warmup_steps,
                lr_min_factor: cli.lr_min_factor,
                boundary_band: cli.boundary_band,
                boundary_gain: cli.boundary_gain,
                backbone_lr_scale: cli.backbone_lr_scale,
                edge_weight: cli.edge_weight,
                bg_clean_weight: cli.bg_clean_weight,
                augment: cli.augment,
                poster_aug: cli.poster_aug,
                copypaste_prob: cli.copypaste_prob,
            })
        }
        Cmd::Eval {
            ckpt,
            data,
            val_frac,
            bank,
            binary_mask,
            alpha_targets,
        } => {
            let cfg = train::cfg_from_dir(&ckpt)?;
            let device = Device::default();
            let model = train::load_model(&ckpt.join("model"), &cfg, &device);
            let dataset = PairDataset::scan(&data, cfg.img_size)?
                .with_binary_mask(binary_mask)
                .with_targets(None, alpha_targets);
            let (_, val) = dataset.split_stratified(val_frac);
            let bank = load_bank(bank, &device)?;
            let m = train::evaluate_split(&model, &dataset, &val, &cfg, bank.as_ref(), &device)?;
            let reference = if m.soft_reference {
                "teacher"
            } else {
                "hard mask"
            };
            println!(
                "val mIoU {:.4} fgIoU {:.4} alphaMAE {:.4} vs {reference} over {} images",
                m.miou,
                m.fg_iou,
                m.alpha_mae,
                val.len()
            );
            Ok(())
        }
        Cmd::Bank {
            data,
            out,
            backbone,
            size,
            num_classes,
            weights,
            limit,
        } => {
            let cfg = base_cfg(&backbone, size, num_classes)?;
            cfg.validate()?;
            let device = Device::default();
            let dataset = PairDataset::scan(&data, cfg.img_size)?;
            let bank = bank::build(&dataset, &cfg, &device, limit, weights.as_deref())?;
            let rows = bank.proto.dims()[0];
            bank.save(&out)?;
            println!(
                "bank: {rows} rows x {} dims -> {}",
                cfg.d_model,
                out.display()
            );
            Ok(())
        }
        Cmd::Export {
            ckpt,
            out,
            backbone,
            size,
            num_classes,
            loops,
            spatial_prior,
            half_head_bias,
            clean_gate,
            global_context,
            slots_per_class,
            check,
        } => {
            #[cfg(not(feature = "onnx"))]
            {
                let _ = (
                    ckpt,
                    out,
                    backbone,
                    size,
                    num_classes,
                    loops,
                    spatial_prior,
                    half_head_bias,
                    clean_gate,
                    global_context,
                    slots_per_class,
                    check,
                );
                Err("onnx export needs --features onnx".to_string())
            }
            #[cfg(feature = "onnx")]
            {
                let device = Device::default();
                let mut cfg = match &ckpt {
                    Some(dir) => train::cfg_from_dir(dir)?,
                    None => {
                        let mut c = base_cfg(&backbone, size, num_classes)?;
                        c.spatial_prior = spatial_prior;
                        c.half_head_bias = half_head_bias;
                        c.clean_gate = clean_gate;
                        c.global_context = global_context;
                        c.slots_per_class = slots_per_class;
                        c.validate()?;
                        c
                    }
                };
                if let Some(loops) = loops {
                    cfg.loops = loops;
                    cfg.max_loops = cfg.max_loops.max(loops);
                }
                let model = match &ckpt {
                    Some(dir) => train::load_model(&dir.join("model"), &cfg, &device),
                    None => visihue_mini::model::VisiHueMini::from_weights(&cfg, &device, None)?,
                };
                visihue_mini::onnx_export::export(&cfg, model, &out, check)
            }
        }
        Cmd::Convert {
            weights,
            out,
            backbone,
            size,
            num_classes,
        } => {
            #[cfg(not(feature = "pytorch"))]
            {
                let _ = (weights, out, backbone, size, num_classes);
                Err("loading Meta weights needs --features pytorch".to_string())
            }
            #[cfg(feature = "pytorch")]
            {
                let cfg = base_cfg(&backbone, size, num_classes)?;
                cfg.validate()?;
                std::fs::create_dir_all(&out)
                    .map_err(|e| format!("create {}: {e}", out.display()))?;
                std::fs::write(
                    out.join("config.json"),
                    serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?,
                )
                .map_err(|e| format!("write config: {e}"))?;
                let device = Device::default();
                let model =
                    visihue_mini::model::VisiHueMini::from_weights(&cfg, &device, Some(&weights))?;
                let path = out.join("model");
                model
                    .save_file(&path)
                    .map_err(|e| format!("save {}: {e}", path.display()))?;
                println!("wrote {}", path.display());
                Ok(())
            }
        }
        Cmd::Infer {
            ckpt,
            image,
            out,
            loops,
            adaptive,
            bank,
        } => {
            let cfg = train::cfg_from_dir(&ckpt)?;
            let device = Device::default();
            let model = train::load_model(&ckpt.join("model"), &cfg, &device);
            let bank = load_bank(bank, &device)?;
            let size = cfg.img_size;
            let chw = load_image(&image, size)?;
            let input = Tensor::<4>::from_data(TensorData::new(chw, [1, 3, size, size]), &device);
            let opts = ForwardOpts {
                loops: loops.unwrap_or(cfg.loops),
                adaptive,
            };
            let result = model.forward(input, &cfg, bank.as_ref(), &opts);
            let alpha = burn::tensor::activation::sigmoid(result.alpha);
            let values: Vec<f32> = alpha
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| format!("alpha readback: {e:?}"))?
                .to_vec();
            let bytes: Vec<u8> = values
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)
                .collect();
            let matte = image::GrayImage::from_raw(size as u32, size as u32, bytes)
                .ok_or("alpha buffer size mismatch")?;
            matte
                .save(&out)
                .map_err(|e| format!("save {}: {e}", out.display()))?;
            println!(
                "wrote {} ({size}x{size}) after {} steps, halt {:?}",
                out.display(),
                result.exec_steps,
                result.halt_steps
            );
            Ok(())
        }
    }
}
