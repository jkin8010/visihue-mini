//! External prototype memory: class-mean patch prototypes read as extra K/V.
//!
//! Plain data, not parameters, so the bank can be rebuilt and swapped without
//! touching the checkpoint. Retrieval is cosine top-k, as in loopxdino/memory.py.

use std::path::Path;

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct ProtoBank {
    /// [K, D] unit-norm prototypes.
    pub proto: Tensor<2>,
}

#[derive(Serialize, Deserialize)]
struct BankMeta {
    k: usize,
    d: usize,
}

impl ProtoBank {
    pub fn from_rows(rows: Vec<f32>, k: usize, d: usize, device: &Device) -> Self {
        assert_eq!(
            rows.len(),
            k * d,
            "bank payload is {}/{} floats",
            rows.len(),
            k * d
        );
        let proto = Tensor::<2>::from_data(TensorData::new(rows, [k, d]), device);
        Self {
            proto: normalize(proto),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let [k, d] = self.proto.dims();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let data = self.proto.clone().into_data();
        let values = data
            .as_slice::<f32>()
            .map_err(|e| format!("bank encode: {e:?}"))?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        let meta = serde_json::to_string(&BankMeta { k, d }).map_err(|e| e.to_string())?;
        std::fs::write(path.with_extension("json"), meta)
            .map_err(|e| format!("write bank meta: {e}"))
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self, String> {
        let meta_path = path.with_extension("json");
        let meta = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
        let BankMeta { k, d } =
            serde_json::from_str(&meta).map_err(|e| format!("parse bank meta: {e}"))?;
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let rows: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Self::from_rows(rows, k, d, device))
    }

    /// Cosine top-k: similarity [B, k] and prototype indices [B, k].
    pub fn retrieve(&self, query: Tensor<2>, top_k: usize) -> (Tensor<2>, Tensor<2, Int>) {
        let k = top_k.clamp(1, self.proto.dims()[0]);
        normalize(query)
            .matmul(self.proto.clone().swap_dims(0, 1))
            .topk_with_indices(k, 1)
    }

    /// Gather prototype vectors for [B, k] indices into [B, k, D].
    pub fn gather(&self, indices: Tensor<2, Int>) -> Tensor<3> {
        let [b, k] = indices.dims();
        let [total, d] = self.proto.dims();
        let idx = indices.reshape([b, k, 1]).expand([b, k, d]);
        self.proto.clone().expand([b, total, d]).gather(1, idx)
    }
}

pub fn normalize(x: Tensor<2>) -> Tensor<2> {
    let norm = x.clone().powf_scalar(2.0).sum_dim(1).sqrt().clamp_min(1e-6);
    x / norm
}
