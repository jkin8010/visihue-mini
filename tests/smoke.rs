//! CPU smoke tests: shapes, 6-scale forward/backward, differential backbone LR, losses,
//! adaptive halting, legacy config deserialisation, and prototype bank I/O.

use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Int, Tensor, TensorData};

use visihue_mini::config::{BackboneSize, MiniConfig};
use visihue_mini::loss::{
    alpha_loss_shaped, bg_clean_loss, boundary_edge_loss, cascade_loss, cross_entropy,
    image_edge_map, multiscale_alpha_loss,
};
use visihue_mini::model::{ForwardOpts, VisiHueMini};

fn tiny_cfg() -> MiniConfig {
    let mut cfg = MiniConfig::for_backbone(BackboneSize::VitS);
    cfg.img_size = 64;
    cfg.num_classes = 2;
    cfg.max_loops = 3;
    cfg.loops = 2;
    cfg.mask_grid = 16;
    cfg.feat_dim = 32;
    cfg.ffn_dim = 128;
    cfg.memory_top_k = 2;
    cfg
}

fn toy_batch(n: usize, size: usize, device: &Device) -> (Tensor<4>, Tensor<3, Int>, Tensor<4>) {
    let image = Tensor::<4>::zeros([n, 3, size, size], device);
    let mask = Tensor::<3, Int>::from_data(
        TensorData::new(vec![0i64; n * size * size], [n, size, size]),
        device,
    );
    let alpha = Tensor::<4>::from_data(
        TensorData::new(vec![0.5f32; n * size * size], [n, 1, size, size]),
        device,
    );
    (image, mask, alpha)
}

#[test]
fn forward_backward_multiscale_and_differential_lr() {
    let device = Device::autodiff(Device::default());
    let mut cfg = tiny_cfg();
    cfg.unfreeze_blocks = 2;
    assert!(cfg.validate().is_ok());

    let mut model = VisiHueMini::from_weights(&cfg, &device, None).unwrap();
    let (image, mask, alpha) = toy_batch(1, cfg.img_size, &device);
    let out = model.forward(
        image.clone(),
        &cfg,
        None,
        &ForwardOpts {
            loops: 2,
            adaptive: false,
        },
    );
    assert_eq!(out.mask.dims(), [1, 2, 64, 64]);
    assert_eq!(out.alpha.dims(), [1, 1, 64, 64]);
    assert_eq!(out.class.dims(), [1, 2, 2]);
    assert_eq!(out.step_masks.len(), 2);
    assert_eq!(out.aux_alphas.len(), 5);
    assert_eq!(out.aux_alphas[0].dims(), [1, 1, 2, 2]);
    assert_eq!(out.aux_alphas[1].dims(), [1, 1, 4, 4]);
    assert_eq!(out.aux_alphas[2].dims(), [1, 1, 8, 8]);
    assert_eq!(out.aux_alphas[3].dims(), [1, 1, 16, 16]);
    assert_eq!(out.aux_alphas[4].dims(), [1, 1, 32, 32]);
    assert_eq!(out.edge_logits.len(), 4);
    assert_eq!(out.edge_logits[0].dims(), [1, 1, 4, 4]);
    assert_eq!(out.edge_logits[1].dims(), [1, 1, 8, 8]);
    assert_eq!(out.edge_logits[2].dims(), [1, 1, 16, 16]);
    assert_eq!(out.edge_logits[3].dims(), [1, 1, 32, 32]);

    let edges = image_edge_map(image);
    let loss = cascade_loss(&out.step_masks, mask, 255, None)
        + alpha_loss_shaped(out.alpha, alpha.clone(), 1.0, 0.3, 2)
        + multiscale_alpha_loss(&out.aux_alphas, &alpha, 1.0) * 0.5
        + boundary_edge_loss(&out.edge_logits, &alpha, &edges) * 0.5;
    let value = loss.clone().into_scalar::<f32>();
    assert!(value.is_finite(), "loss must be finite, got {value}");

    let mut raw_grads = loss.backward();
    let bb_grads = GradientsParams::from_module(&mut raw_grads, &model.backbone);
    let rest_grads = GradientsParams::from_module(&mut raw_grads, &model);
    assert!(
        !bb_grads.is_empty(),
        "unfrozen backbone blocks must get grads"
    );
    assert!(!rest_grads.is_empty(), "decoder and pyramid must get grads");
    let mut bb_optim = AdamWConfig::new().init();
    let mut optim = AdamWConfig::new().init();
    model.backbone = bb_optim.step(5e-6, model.backbone, bb_grads);
    let _model = optim.step(1e-4, model, rest_grads);
}

#[test]
fn cross_entropy_prefers_correct_class() {
    let device = Device::default();
    let mut logits = vec![0.0f32; 3 * 4];
    logits[4..8].iter_mut().for_each(|v| *v = 8.0);
    let logits = Tensor::<4>::from_data(TensorData::new(logits, [1, 3, 2, 2]), &device);
    let target = Tensor::<3, Int>::from_data(TensorData::new(vec![1i64; 4], [1, 2, 2]), &device);
    let good = cross_entropy(logits.clone(), target, 255, None).into_scalar::<f32>();
    let wrong = Tensor::<3, Int>::from_data(TensorData::new(vec![2i64; 4], [1, 2, 2]), &device);
    let bad = cross_entropy(logits, wrong, 255, None).into_scalar::<f32>();
    assert!(good < bad && good < 0.01);
}

#[test]
fn adaptive_loops_stop_early_when_signals_settle() {
    let device = Device::default();
    let mut cfg = tiny_cfg();
    cfg.adaptive.eps = 0.05;
    cfg.adaptive.eta = 10.0;
    cfg.adaptive.t_min = 2;
    let model = VisiHueMini::from_weights(&cfg, &device, None).unwrap();
    let (image, _, _) = toy_batch(1, cfg.img_size, &device);
    let out = model.forward(
        image,
        &cfg,
        None,
        &ForwardOpts {
            loops: 3,
            adaptive: true,
        },
    );
    assert!(out.exec_steps <= 3 && out.exec_steps >= cfg.adaptive.t_min);
    assert_eq!(out.halt_steps.len(), 1);
}

#[test]
fn old_config_without_backbone_norm_loads_false() {
    let cfg = MiniConfig::for_backbone(BackboneSize::VitS);
    assert!(cfg.backbone_norm, "new configs enable ImageNet norm");
    let json = serde_json::to_string(&cfg).unwrap();
    let stripped = json.replace(",\"backbone_norm\":true", "");
    assert!(!stripped.contains("backbone_norm"));
    let parsed: MiniConfig = serde_json::from_str(&stripped).expect("legacy config");
    assert!(!parsed.backbone_norm, "legacy config keeps raw [0,1]");
    assert!(
        !parsed.spatial_prior,
        "legacy config disables spatial_prior"
    );
    assert!(
        !parsed.half_head_bias,
        "legacy config disables half_head_bias"
    );
    assert!(!parsed.clean_gate, "legacy config disables clean_gate");
    assert!(
        !parsed.global_context,
        "legacy config disables global_context"
    );
    assert_eq!(
        parsed.slots_per_class, 0,
        "legacy config keeps single slot per class"
    );
}

#[test]
fn spatial_prior_and_half_head_bias_forward_backward() {
    let device = Device::autodiff(Device::default());
    let mut cfg = tiny_cfg();
    cfg.spatial_prior = true;
    cfg.half_head_bias = true;
    assert!(cfg.validate().is_ok());

    let model = VisiHueMini::from_weights(&cfg, &device, None).unwrap();
    let (image, mask, alpha) = toy_batch(1, cfg.img_size, &device);
    let out = model.forward(
        image.clone(),
        &cfg,
        None,
        &ForwardOpts {
            loops: 2,
            adaptive: false,
        },
    );
    assert_eq!(out.mask.dims(), [1, 2, 64, 64]);
    assert_eq!(out.alpha.dims(), [1, 1, 64, 64]);
    assert_eq!(out.class.dims(), [1, 2, 2]);

    let edges = image_edge_map(image);
    let loss = cascade_loss(&out.step_masks, mask, 255, None)
        + alpha_loss_shaped(out.alpha, alpha.clone(), 1.0, 0.3, 2)
        + multiscale_alpha_loss(&out.aux_alphas, &alpha, 1.0) * 0.5
        + boundary_edge_loss(&out.edge_logits, &alpha, &edges) * 0.5;
    let value = loss.clone().into_scalar::<f32>();
    assert!(value.is_finite(), "loss must be finite, got {value}");

    let raw_grads = loss.backward();
    let grads = GradientsParams::from_grads(raw_grads, &model);
    assert!(!grads.is_empty(), "spatial_prior model must produce grads");
    let mut optim = AdamWConfig::new().init();
    let _model = optim.step(1e-4, model, grads);
}

#[test]
fn v04_clean_gate_global_context_and_multi_slot_forward_backward() {
    let device = Device::autodiff(Device::default());
    let mut cfg = tiny_cfg();
    cfg.spatial_prior = true;
    cfg.half_head_bias = true;
    cfg.clean_gate = true;
    cfg.global_context = true;
    cfg.slots_per_class = 4;
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.total_queries(), 8);

    let model = VisiHueMini::from_weights(&cfg, &device, None).unwrap();
    let (image, mask, alpha) = toy_batch(1, cfg.img_size, &device);
    let out = model.forward(
        image.clone(),
        &cfg,
        None,
        &ForwardOpts {
            loops: 2,
            adaptive: false,
        },
    );
    // Exported tensor contract stays strictly [B, C, S, S], [B, 1, S, S], [B, C, C].
    assert_eq!(out.mask.dims(), [1, 2, 64, 64]);
    assert_eq!(out.alpha.dims(), [1, 1, 64, 64]);
    assert_eq!(out.class.dims(), [1, 2, 2]);

    let edges = image_edge_map(image);
    let loss = cascade_loss(&out.step_masks, mask, 255, None)
        + alpha_loss_shaped(out.alpha.clone(), alpha.clone(), 1.0, 0.3, 2)
        + multiscale_alpha_loss(&out.aux_alphas, &alpha, 1.0) * 0.5
        + boundary_edge_loss(&out.edge_logits, &alpha, &edges) * 0.5
        + bg_clean_loss(out.alpha, alpha) * 1.0;
    let value = loss.clone().into_scalar::<f32>();
    assert!(value.is_finite(), "v0.4 loss must be finite, got {value}");

    let raw_grads = loss.backward();
    let grads = GradientsParams::from_grads(raw_grads, &model);
    assert!(!grads.is_empty(), "v0.4 model must produce grads");
    let mut optim = AdamWConfig::new().init();
    let _model = optim.step(1e-4, model, grads);
}

#[test]
fn bank_roundtrips_through_disk() {
    let device = Device::default();
    let rows: Vec<f32> = (0..12).map(|i| i as f32 / 12.0).collect();
    let bank = visihue_mini::memory::ProtoBank::from_rows(rows, 3, 4, &device);
    let dir = std::env::temp_dir().join("visihue-mini-bank-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bank.bin");
    bank.save(&path).unwrap();
    let loaded = visihue_mini::memory::ProtoBank::load(&path, &device).unwrap();
    assert_eq!(loaded.proto.dims(), [3, 4]);
    let values: Vec<f32> = loaded.proto.into_data().as_slice::<f32>().unwrap().to_vec();
    let original: Vec<f32> = bank.proto.into_data().as_slice::<f32>().unwrap().to_vec();
    for (a, b) in values.iter().zip(original.iter()) {
        assert!((a - b).abs() < 1e-6, "bank value drifted: {a} vs {b}");
    }
}
