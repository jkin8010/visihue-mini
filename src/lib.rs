//! visihue-mini - looped DINOv3 matting on Burn.
//!
//! Port of loopxDINOMatte (Python/PyTorch) onto a frozen DINOv3 ViT from
//! burn_dinov3: a parameter-shared looped cross-attention decoder, an external
//! prototype memory read as extra K/V, mask-guided attention bias and a matte head.

pub mod adaptive;
pub mod bank;
pub mod config;
pub mod data;
pub mod decoder;
pub mod head;
pub mod loss;
pub mod memory;
pub mod model;
pub mod progress;
pub mod pyramid;
pub mod train;

#[cfg(feature = "onnx")]
pub mod onnx_export;
