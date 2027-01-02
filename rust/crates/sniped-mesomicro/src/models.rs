//! Pure-safe-Rust implementation of all 5 frozen MESOMICRO-V2 inference modules:
//!   1. `MesoFMV2Step4` (`mesofm_v2_step4_frozen.pt`, 170,589 params)
//!   2. `MicroFMSnipedV4R2` (`microfm_sniped_v4_r2.pt`, CT-GatedSSM + Slow FiLM + Taker Head)
//!   3. `MesoLifecycleQSocketV1` (`mesofm_microfm_socket_v1.pt`, 4,182 params, zero static group ID)
//!   4. `LifecycleQSocketV2` (`microfm_lifecycle_q_v2.pt`, 4,634 params, true Group C `lc16`)
//!   5. `RidgeMesoMicroEntryScorer` (`alpha=120`, `tau_v=+0.08`)

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kernels::micro1hz::{
    extract_micro_1hz_scaled, BarRow13, Micro1HzTelemetry, MICRO_FAST_DIM, MICRO_SEQ_LEN,
    MICRO_SLOW_DIM,
};
use crate::kernels::regime::{
    compute_clock_features, compute_regime_features_v2_step3, prepare_1m_arrays, resample_from_1m,
    ONE_MIN_MS, PreparedTfBars, Raw1mCandles, N_REGIME_FEAT_STEP3,
};
use crate::kernels::smc::{compute_tf_features_v2_step2, N_TF_FEAT_STEP2};
use crate::math::{
    gelu_f32, layernorm_f32, linear_row_f32, sgemm_32_f32, sigmoid_f32, silu_f32, softmax_f32,
    softplus_f32,
};
use crate::npz::{transpose_2d_f32, NpzArchive, NpzError};

pub const CLOCK_MIN_V2: i64 = 5;
pub const N_CTX_FEAT_STEP2: usize = 32;
pub const H2_PENULT_DIM: usize = 64;
pub const LC16_DIM: usize = 16;
pub const MESO_SUMMARY_8_DIM: usize = 8;
pub const NUM_ACTIONS: usize = 5;

pub const ACTION_HOLD: usize = 0;
pub const ACTION_CLOSE: usize = 1;
pub const ACTION_RENEW_SHOT: usize = 2;
pub const ACTION_LOCK: usize = 3;
pub const ACTION_FLIP: usize = 4;

fn load_weight_transposed(z: &NpzArchive, key: &str) -> Result<(usize, usize, Vec<f32>), NpzError> {
    let (shape, data) = z.get_f32(key)?;
    if shape.len() != 2 {
        return Err(NpzError::Npy {
            name: key.to_string(),
            reason: format!("expected 2D weight, got shape {shape:?}"),
        });
    }
    let out_dim = shape[0];
    let in_dim = shape[1];
    Ok((in_dim, out_dim, transpose_2d_f32(data, out_dim, in_dim)))
}

fn load_vec_f32(z: &NpzArchive, key: &str) -> Result<Vec<f32>, NpzError> {
    let (_, data) = z.get_f32(key)?;
    Ok(data.to_vec())
}

// ---------------------------------------------------------------------------
// 1. MesoFM v2 Step 4 (170,589 params)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CausalTCNV2 {
    pub seq_len: usize,
    pub d_model: usize,
    pub d_attn: usize,
    attn_scale: f32,
    idx1: Vec<usize>,
    idx2: Vec<usize>,
    idx3: Vec<usize>,
    proj_wt: Vec<f32>,
    proj_b: Vec<f32>,
    c1_wt: Vec<f32>,
    c1_b: Vec<f32>,
    c2_wt: Vec<f32>,
    c2_b: Vec<f32>,
    c3_wt: Vec<f32>,
    c3_b: Vec<f32>,
    pool: Option<EventAttentionPool>,
    skip_wt: Vec<f32>,
    skip_b: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct EventAttentionPool {
    qkv_wt: Vec<f32>,
    pos_k: Vec<f32>,
    out_wt: Vec<f32>,
    out_b: Vec<f32>,
    gate: f32,
}

impl CausalTCNV2 {
    pub fn from_npz(
        z: &NpzArchive,
        prefix: &str,
        seq_len: usize,
        d_model: usize,
        d_attn: usize,
    ) -> Result<Self, NpzError> {
        let load_idx = |suffix: &str| -> Result<Vec<usize>, NpzError> {
            let key = format!("{prefix}.{suffix}");
            let (_, raw) = z.get_i64(&key)?;
            if raw.len() != 3 * seq_len {
                return Err(NpzError::Npy {
                    name: key,
                    reason: format!("expected idx len {}, got {}", 3 * seq_len, raw.len()),
                });
            }
            Ok(raw.iter().map(|&v| v as usize).collect())
        };

        let idx1 = load_idx("idx1")?;
        let idx2 = load_idx("idx2")?;
        let idx3 = load_idx("idx3")?;

        let (_, _, proj_wt) = load_weight_transposed(z, &format!("{prefix}.proj.weight"))?;
        let proj_b = load_vec_f32(z, &format!("{prefix}.proj.bias"))?;
        let (_, _, c1_wt) = load_weight_transposed(z, &format!("{prefix}.c1.weight"))?;
        let c1_b = load_vec_f32(z, &format!("{prefix}.c1.bias"))?;
        let (_, _, c2_wt) = load_weight_transposed(z, &format!("{prefix}.c2.weight"))?;
        let c2_b = load_vec_f32(z, &format!("{prefix}.c2.bias"))?;
        let (_, _, c3_wt) = load_weight_transposed(z, &format!("{prefix}.c3.weight"))?;
        let c3_b = load_vec_f32(z, &format!("{prefix}.c3.bias"))?;

        let qkv_key = format!("{prefix}.pool.qkv_proj.weight");
        let pool = if z.contains(&qkv_key) {
            let (_, _, qkv_wt) = load_weight_transposed(z, &qkv_key)?;
            let pos_k = load_vec_f32(z, &format!("{prefix}.pool.pos_k"))?;
            let (_, _, out_wt) =
                load_weight_transposed(z, &format!("{prefix}.pool.out_proj.weight"))?;
            let out_b = load_vec_f32(z, &format!("{prefix}.pool.out_proj.bias"))?;
            let gate = load_vec_f32(z, &format!("{prefix}.pool.gate"))?[0];
            Some(EventAttentionPool {
                qkv_wt,
                pos_k,
                out_wt,
                out_b,
                gate,
            })
        } else {
            None
        };

        let (_, _, skip_wt) = load_weight_transposed(z, &format!("{prefix}.skip.weight"))?;
        let skip_b = load_vec_f32(z, &format!("{prefix}.skip.bias"))?;
        let norm_w = load_vec_f32(z, &format!("{prefix}.norm.weight"))?;
        let norm_b = load_vec_f32(z, &format!("{prefix}.norm.bias"))?;

        Ok(Self {
            seq_len,
            d_model,
            d_attn,
            attn_scale: (d_attn as f64).powf(-0.5) as f32,
            idx1,
            idx2,
            idx3,
            proj_wt,
            proj_b,
            c1_wt,
            c1_b,
            c2_wt,
            c2_b,
            c3_wt,
            c3_b,
            pool,
            skip_wt,
            skip_b,
            norm_w,
            norm_b,
        })
    }

    /// Forward pass for a single normalized sequence `x` of shape `(seq_len, 34)` -> `[d_model]`.
    pub fn forward_one(&self, x: &[f32], out: &mut [f32]) {
        let l = self.seq_len;
        let d = self.d_model;
        let c_in = x.len() / l;
        debug_assert_eq!(x.len(), l * c_in);
        debug_assert_eq!(out.len(), d);

        // b_buf holds [zero_pad (1, d); h (l, d)] -> (l + 1) * d
        let mut b_buf = vec![0.0f32; (l + 1) * d];
        for t in 0..l {
            let x_row = &x[t * c_in..(t + 1) * c_in];
            let h_row = &mut b_buf[(t + 1) * d..(t + 2) * d];
            linear_row_f32(x_row, &self.proj_wt, Some(&self.proj_b), c_in, d, h_row);
            for v in h_row.iter_mut() {
                *v = silu_f32(*v);
            }
        }

        let mut next_h = vec![0.0f32; l * d];
        let mut cat3 = vec![0.0f32; 3 * d];
        let mut conv_out = vec![0.0f32; d];

        for (idxs, w_t, bias) in [
            (&self.idx1, &self.c1_wt, &self.c1_b),
            (&self.idx2, &self.c2_wt, &self.c2_b),
            (&self.idx3, &self.c3_wt, &self.c3_b),
        ] {
            for t in 0..l {
                let i0 = idxs[3 * t];
                let i1 = idxs[3 * t + 1];
                let i2 = idxs[3 * t + 2];
                cat3[0..d].copy_from_slice(&b_buf[i0 * d..(i0 + 1) * d]);
                cat3[d..2 * d].copy_from_slice(&b_buf[i1 * d..(i1 + 1) * d]);
                cat3[2 * d..3 * d].copy_from_slice(&b_buf[i2 * d..(i2 + 1) * d]);
                linear_row_f32(&cat3, w_t, Some(bias), 3 * d, d, &mut conv_out);
                let cur_h = &b_buf[(t + 1) * d..(t + 2) * d];
                let dst_h = &mut next_h[t * d..(t + 1) * d];
                for j in 0..d {
                    dst_h[j] = cur_h[j] + silu_f32(conv_out[j]);
                }
            }
            b_buf[d..(l + 1) * d].copy_from_slice(&next_h);
        }

        let h_final = &b_buf[d..(l + 1) * d];
        let mut pooled = h_final[(l - 1) * d..l * d].to_vec();

        if let Some(pool) = &self.pool {
            let da = self.d_attn;
            let mut qkv = vec![0.0f32; l * 3 * da];
            for t in 0..l {
                linear_row_f32(
                    &h_final[t * d..(t + 1) * d],
                    &pool.qkv_wt,
                    None,
                    d,
                    3 * da,
                    &mut qkv[t * 3 * da..(t + 1) * 3 * da],
                );
            }
            let q = &qkv[(l - 1) * 3 * da..(l - 1) * 3 * da + da];
            let mut scores = vec![0.0f32; l];
            for t in 0..l {
                let k_base = &qkv[t * 3 * da + da..t * 3 * da + 2 * da];
                let pk = &pool.pos_k[t * da..(t + 1) * da];
                let mut dot = 0.0f32;
                for j in 0..da {
                    dot += q[j] * (k_base[j] + pk[j]);
                }
                scores[t] = dot * self.attn_scale;
            }
            let mut attn = vec![0.0f32; l];
            softmax_f32(&scores, &mut attn);
            let mut ctx_v = vec![0.0f32; da];
            for t in 0..l {
                let w = attn[t];
                let v_row = &qkv[t * 3 * da + 2 * da..(t + 1) * 3 * da];
                for j in 0..da {
                    ctx_v[j] += w * v_row[j];
                }
            }
            let mut ctx_proj = vec![0.0f32; d];
            linear_row_f32(&ctx_v, &pool.out_wt, Some(&pool.out_b), da, d, &mut ctx_proj);
            for j in 0..d {
                pooled[j] += pool.gate * ctx_proj[j];
            }
        }

        let x_last = &x[(l - 1) * c_in..l * c_in];
        let mut skip_out = vec![0.0f32; d];
        linear_row_f32(x_last, &self.skip_wt, Some(&self.skip_b), c_in, d, &mut skip_out);
        for j in 0..d {
            pooled[j] += skip_out[j];
        }
        layernorm_f32(&pooled, &self.norm_w, &self.norm_b, 1e-5, out);
    }
}

#[derive(Debug, Clone)]
pub struct MesoStep4Output {
    pub z_regime: [f32; 16],
    pub z_meso: [f32; 64],
    pub mu_ret_bps: [f32; 4],
    pub sigma_ret_bps: [f32; 4],
    pub z_edge_h: [f32; 4],
    pub up_q50_bps: [f32; 4],
    pub up_q80_bps: [f32; 4],
    pub dn_q50_bps: [f32; 4],
    pub dn_q80_bps: [f32; 4],
    pub pred_liq_logits: [[f32; 4]; 4],
    pub pred_toxic_logits: [f32; 2],
    pub p_liq50_1h: [f32; 2],
    pub p_liq50_3h: [f32; 2],
    pub p_liq100_1h: [f32; 2],
    pub p_tox: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct MesoFMV2Step4 {
    pub d: usize,
    pub nh: usize,
    pub hd: usize,
    attn_scale: f32,
    pub input_clip: f32,
    sigma_min_bps: f32,
    sigma_max_bps: f32,
    log1p_exc_max: f32,
    log_temp_min: f32,
    log_temp_max: f32,
    liq_bias_clip: f32,
    seq_med: [f32; 34],
    seq_iqr: [f32; 34],
    ctx_med: [f32; 32],
    ctx_iqr: [f32; 32],
    reg_med: [f32; 20],
    reg_iqr: [f32; 20],
    h_sqrt_scale: [f32; 4],
    pub enc_1m: CausalTCNV2,
    pub enc_3m: CausalTCNV2,
    pub enc_5m: CausalTCNV2,
    pub enc_15m: CausalTCNV2,
    ctx_lin_wt: Vec<f32>,
    ctx_lin_b: Vec<f32>,
    ctx_norm_w: Vec<f32>,
    ctx_norm_b: Vec<f32>,
    reg_fc1_wt: Vec<f32>,
    reg_fc1_b: Vec<f32>,
    reg_norm_w: Vec<f32>,
    reg_norm_b: Vec<f32>,
    reg_fc2_wt: Vec<f32>,
    reg_fc2_b: Vec<f32>,
    reg_out_norm_w: Vec<f32>,
    reg_out_norm_b: Vec<f32>,
    reg_z_scale: f32,
    liq_temp_wt: Vec<f32>,
    liq_temp_b: Vec<f32>,
    liq_bias_wt: Vec<f32>,
    liq_bias_b: Vec<f32>,
    attn_qkv_wt: Vec<f32>,
    attn_qkv_b: Vec<f32>,
    attn_out_wt: Vec<f32>,
    attn_out_b: Vec<f32>,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    film1_wt: Vec<f32>,
    film1_b: Vec<f32>,
    film2_wt: Vec<f32>,
    film2_b: Vec<f32>,
    tr1_wt: Vec<f32>,
    tr1_b: Vec<f32>,
    tr_norm1_w: Vec<f32>,
    tr_norm1_b: Vec<f32>,
    tr2_wt: Vec<f32>,
    tr2_b: Vec<f32>,
    tr_norm2_w: Vec<f32>,
    tr_norm2_b: Vec<f32>,
    head_film_wt: Vec<f32>,
    head_film_b: Vec<f32>,
    ret_fc1_wt: Vec<f32>,
    ret_fc1_b: Vec<f32>,
    ret_fc2_wt: Vec<f32>,
    ret_fc2_b: Vec<f32>,
    risk_fc1_wt: Vec<f32>,
    risk_fc1_b: Vec<f32>,
    risk_fc2_wt: Vec<f32>,
    risk_fc2_b: Vec<f32>,
    tox_fc1_wt: Vec<f32>,
    tox_fc1_b: Vec<f32>,
    tox_fc2_wt: Vec<f32>,
    tox_fc2_b: Vec<f32>,
}

fn copy_fixed<const N: usize>(z: &NpzArchive, key: &str) -> Result<[f32; N], NpzError> {
    let (_, slice) = z.get_f32(key)?;
    if slice.len() != N {
        return Err(NpzError::Npy {
            name: key.to_string(),
            reason: format!("expected length {N}, got {}", slice.len()),
        });
    }
    let mut arr = [0.0f32; N];
    arr.copy_from_slice(slice);
    Ok(arr)
}

impl MesoFMV2Step4 {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let cfg: Value = serde_json::from_str(z.get_str("meso__model_config_json")?).map_err(
            |err| NpzError::Npy {
                name: "meso__model_config_json".to_string(),
                reason: err.to_string(),
            },
        )?;
        let d = cfg["d_scale"].as_u64().unwrap_or(44) as usize;
        let nh = cfg["attn_heads"].as_u64().unwrap_or(4) as usize;
        let hd = d / nh;
        let ea_dim = cfg["event_attn_dim"].as_u64().unwrap_or(9) as usize;
        let input_clip = cfg["input_clip"].as_f64().unwrap_or(6.0) as f32;
        let sigma_min_bps = cfg["sigma_min_bps"].as_f64().unwrap_or(5.0) as f32;
        let sigma_max_bps = cfg["sigma_max_bps"].as_f64().unwrap_or(400.0) as f32;
        let log1p_exc_max = cfg["log1p_exc_max"].as_f64().unwrap_or(6.5) as f32;
        let log_temp_min = cfg["liq_temp_min"].as_f64().unwrap_or(0.5).ln() as f32;
        let log_temp_max = cfg["liq_temp_max"].as_f64().unwrap_or(3.0).ln() as f32;
        let liq_bias_clip = cfg["liq_bias_clip"].as_f64().unwrap_or(1.0) as f32;

        Ok(Self {
            d,
            nh,
            hd,
            attn_scale: (hd as f64).powf(-0.5) as f32,
            input_clip,
            sigma_min_bps,
            sigma_max_bps,
            log1p_exc_max,
            log_temp_min,
            log_temp_max,
            liq_bias_clip,
            seq_med: copy_fixed(z, "meso__seq_med")?,
            seq_iqr: copy_fixed(z, "meso__seq_iqr")?,
            ctx_med: copy_fixed(z, "meso__ctx_med")?,
            ctx_iqr: copy_fixed(z, "meso__ctx_iqr")?,
            reg_med: copy_fixed(z, "meso__reg_med")?,
            reg_iqr: copy_fixed(z, "meso__reg_iqr")?,
            h_sqrt_scale: copy_fixed(z, "meso__h_sqrt_scale")?,
            enc_1m: CausalTCNV2::from_npz(
                z,
                "meso__enc_1m",
                cfg["seq_len_1m"].as_u64().unwrap_or(15) as usize,
                d,
                ea_dim,
            )?,
            enc_3m: CausalTCNV2::from_npz(
                z,
                "meso__enc_3m",
                cfg["seq_len_3m"].as_u64().unwrap_or(10) as usize,
                d,
                ea_dim,
            )?,
            enc_5m: CausalTCNV2::from_npz(
                z,
                "meso__enc_5m",
                cfg["seq_len_5m"].as_u64().unwrap_or(12) as usize,
                d,
                ea_dim,
            )?,
            enc_15m: CausalTCNV2::from_npz(
                z,
                "meso__enc_15m",
                cfg["seq_len_15m"].as_u64().unwrap_or(24) as usize,
                d,
                ea_dim,
            )?,
            ctx_lin_wt: load_weight_transposed(z, "meso__ctx_lin.weight")?.2,
            ctx_lin_b: load_vec_f32(z, "meso__ctx_lin.bias")?,
            ctx_norm_w: load_vec_f32(z, "meso__ctx_norm.weight")?,
            ctx_norm_b: load_vec_f32(z, "meso__ctx_norm.bias")?,
            reg_fc1_wt: load_weight_transposed(z, "meso__regime_encoder.fc1.weight")?.2,
            reg_fc1_b: load_vec_f32(z, "meso__regime_encoder.fc1.bias")?,
            reg_norm_w: load_vec_f32(z, "meso__regime_encoder.norm.weight")?,
            reg_norm_b: load_vec_f32(z, "meso__regime_encoder.norm.bias")?,
            reg_fc2_wt: load_weight_transposed(z, "meso__regime_encoder.fc2.weight")?.2,
            reg_fc2_b: load_vec_f32(z, "meso__regime_encoder.fc2.bias")?,
            reg_out_norm_w: load_vec_f32(z, "meso__regime_encoder.out_norm.weight")?,
            reg_out_norm_b: load_vec_f32(z, "meso__regime_encoder.out_norm.bias")?,
            reg_z_scale: load_vec_f32(z, "meso__regime_encoder.z_scale")?[0],
            liq_temp_wt: load_weight_transposed(z, "meso__liq_calibrator.temp_head.weight")?.2,
            liq_temp_b: load_vec_f32(z, "meso__liq_calibrator.temp_head.bias")?,
            liq_bias_wt: load_weight_transposed(z, "meso__liq_calibrator.bias_head.weight")?.2,
            liq_bias_b: load_vec_f32(z, "meso__liq_calibrator.bias_head.bias")?,
            attn_qkv_wt: load_weight_transposed(z, "meso__attn_qkv.weight")?.2,
            attn_qkv_b: load_vec_f32(z, "meso__attn_qkv.bias")?,
            attn_out_wt: load_weight_transposed(z, "meso__attn_out.weight")?.2,
            attn_out_b: load_vec_f32(z, "meso__attn_out.bias")?,
            attn_norm_w: load_vec_f32(z, "meso__attn_norm.weight")?,
            attn_norm_b: load_vec_f32(z, "meso__attn_norm.bias")?,
            film1_wt: load_weight_transposed(z, "meso__film1.weight")?.2,
            film1_b: load_vec_f32(z, "meso__film1.bias")?,
            film2_wt: load_weight_transposed(z, "meso__film2.weight")?.2,
            film2_b: load_vec_f32(z, "meso__film2.bias")?,
            tr1_wt: load_weight_transposed(z, "meso__tr1.weight")?.2,
            tr1_b: load_vec_f32(z, "meso__tr1.bias")?,
            tr_norm1_w: load_vec_f32(z, "meso__tr_norm1.weight")?,
            tr_norm1_b: load_vec_f32(z, "meso__tr_norm1.bias")?,
            tr2_wt: load_weight_transposed(z, "meso__tr2.weight")?.2,
            tr2_b: load_vec_f32(z, "meso__tr2.bias")?,
            tr_norm2_w: load_vec_f32(z, "meso__tr_norm2.weight")?,
            tr_norm2_b: load_vec_f32(z, "meso__tr_norm2.bias")?,
            head_film_wt: load_weight_transposed(z, "meso__head_film.weight")?.2,
            head_film_b: load_vec_f32(z, "meso__head_film.bias")?,
            ret_fc1_wt: load_weight_transposed(z, "meso__ret_fc1.weight")?.2,
            ret_fc1_b: load_vec_f32(z, "meso__ret_fc1.bias")?,
            ret_fc2_wt: load_weight_transposed(z, "meso__ret_fc2.weight")?.2,
            ret_fc2_b: load_vec_f32(z, "meso__ret_fc2.bias")?,
            risk_fc1_wt: load_weight_transposed(z, "meso__risk_fc1.weight")?.2,
            risk_fc1_b: load_vec_f32(z, "meso__risk_fc1.bias")?,
            risk_fc2_wt: load_weight_transposed(z, "meso__risk_fc2.weight")?.2,
            risk_fc2_b: load_vec_f32(z, "meso__risk_fc2.bias")?,
            tox_fc1_wt: load_weight_transposed(z, "meso__tox_fc1.weight")?.2,
            tox_fc1_b: load_vec_f32(z, "meso__tox_fc1.bias")?,
            tox_fc2_wt: load_weight_transposed(z, "meso__tox_fc2.weight")?.2,
            tox_fc2_b: load_vec_f32(z, "meso__tox_fc2.bias")?,
        })
    }

    fn scale_seq(&self, src: &[f32], seq_len: usize) -> Vec<f32> {
        debug_assert_eq!(src.len(), seq_len * 34);
        let c = self.input_clip;
        let mut dst = vec![0.0f32; seq_len * 34];
        for t in 0..seq_len {
            let s_row = &src[t * 34..(t + 1) * 34];
            let d_row = &mut dst[t * 34..(t + 1) * 34];
            for j in 0..34 {
                d_row[j] = ((s_row[j] - self.seq_med[j]) / self.seq_iqr[j]).clamp(-c, c);
            }
        }
        dst
    }

    /// Single-sample forward pass matching `PureNumpyMesoFMV2Step4.forward`.
    pub fn forward_one(
        &self,
        x1: &[f32],
        x3: &[f32],
        x5: &[f32],
        x15: &[f32],
        xctx: &[f32; 32],
        x_regime: &[f32; 20],
    ) -> MesoStep4Output {
        let d = self.d; // 44
        let l15 = self.enc_15m.seq_len; // 24
        let x15_last = &x15[(l15 - 1) * 34..l15 * 34];
        let atr15_bps = ((f64::from(x15_last[15]) + 3.0)
            .clamp(0.1, 7.5)
            .exp_m1())
        .clamp(5.0, 200.0) as f32;
        let atr_scale: [f32; 4] = [
            atr15_bps * self.h_sqrt_scale[0],
            atr15_bps * self.h_sqrt_scale[1],
            atr15_bps * self.h_sqrt_scale[2],
            atr15_bps * self.h_sqrt_scale[3],
        ];

        let c = self.input_clip;
        let n1 = self.scale_seq(x1, self.enc_1m.seq_len);
        let n3 = self.scale_seq(x3, self.enc_3m.seq_len);
        let n5 = self.scale_seq(x5, self.enc_5m.seq_len);
        let n15 = self.scale_seq(x15, l15);

        let mut nc = [0.0f32; 32];
        for j in 0..32 {
            nc[j] = ((xctx[j] - self.ctx_med[j]) / self.ctx_iqr[j]).clamp(-c, c);
        }
        let mut nreg = [0.0f32; 20];
        for j in 0..20 {
            nreg[j] = ((x_regime[j] - self.reg_med[j]) / self.reg_iqr[j]).clamp(-c, c);
        }

        let mut tokens = vec![0.0f32; 5 * d];
        self.enc_1m.forward_one(&n1, &mut tokens[0..d]);
        self.enc_3m.forward_one(&n3, &mut tokens[d..2 * d]);
        self.enc_5m.forward_one(&n5, &mut tokens[2 * d..3 * d]);
        self.enc_15m.forward_one(&n15, &mut tokens[3 * d..4 * d]);

        let mut ctx_h = vec![0.0f32; d];
        linear_row_f32(&nc, &self.ctx_lin_wt, Some(&self.ctx_lin_b), 32, d, &mut ctx_h);
        for v in ctx_h.iter_mut() {
            *v = silu_f32(*v);
        }
        layernorm_f32(
            &ctx_h,
            &self.ctx_norm_w,
            &self.ctx_norm_b,
            1e-5,
            &mut tokens[4 * d..5 * d],
        );

        // 5-token multi-head self-attention (nh=4, hd=11)
        let mut qkv = vec![0.0f32; 5 * 3 * d];
        for tok in 0..5 {
            linear_row_f32(
                &tokens[tok * d..(tok + 1) * d],
                &self.attn_qkv_wt,
                Some(&self.attn_qkv_b),
                d,
                3 * d,
                &mut qkv[tok * 3 * d..(tok + 1) * 3 * d],
            );
        }
        let mut attn_concat = vec![0.0f32; 5 * d];
        for h_idx in 0..self.nh {
            let hd = self.hd;
            for tq in 0..5 {
                let q_off = tq * 3 * d + h_idx * hd;
                let q_vec = &qkv[q_off..q_off + hd];
                let mut scores = [0.0f32; 5];
                for (tk, score_slot) in scores.iter_mut().enumerate() {
                    let k_off = tk * 3 * d + d + h_idx * hd;
                    let k_vec = &qkv[k_off..k_off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_vec[j] * k_vec[j];
                    }
                    *score_slot = dot * self.attn_scale;
                }
                let mut aw = [0.0f32; 5];
                softmax_f32(&scores, &mut aw);
                let dst = &mut attn_concat[tq * d + h_idx * hd..tq * d + (h_idx + 1) * hd];
                dst.fill(0.0);
                for (tk, &w) in aw.iter().enumerate() {
                    let v_off = tk * 3 * d + 2 * d + h_idx * hd;
                    let v_vec = &qkv[v_off..v_off + hd];
                    for j in 0..hd {
                        dst[j] += w * v_vec[j];
                    }
                }
            }
        }
        let mut flat = vec![0.0f32; 5 * d];
        let mut ao = vec![0.0f32; d];
        let mut res_tok = vec![0.0f32; d];
        for tok in 0..5 {
            linear_row_f32(
                &attn_concat[tok * d..(tok + 1) * d],
                &self.attn_out_wt,
                Some(&self.attn_out_b),
                d,
                d,
                &mut ao,
            );
            for j in 0..d {
                res_tok[j] = tokens[tok * d + j] + ao[j];
            }
            layernorm_f32(
                &res_tok,
                &self.attn_norm_w,
                &self.attn_norm_b,
                1e-5,
                &mut flat[tok * d..(tok + 1) * d],
            );
        }

        // RegimeEncoderV2Step4 (20 -> 32 -> 16)
        let reg_hid = self.reg_fc1_b.len(); // 32
        let mut reg_h1 = vec![0.0f32; reg_hid];
        linear_row_f32(&nreg, &self.reg_fc1_wt, Some(&self.reg_fc1_b), 20, reg_hid, &mut reg_h1);
        for v in reg_h1.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut rh = vec![0.0f32; reg_hid];
        layernorm_f32(&reg_h1, &self.reg_norm_w, &self.reg_norm_b, 1e-5, &mut rh);

        let mut reg_h2 = [0.0f32; 16];
        linear_row_f32(&rh, &self.reg_fc2_wt, Some(&self.reg_fc2_b), reg_hid, 16, &mut reg_h2);
        let mut z_regime = [0.0f32; 16];
        layernorm_f32(
            &reg_h2,
            &self.reg_out_norm_w,
            &self.reg_out_norm_b,
            1e-5,
            &mut z_regime,
        );
        for v in z_regime.iter_mut() {
            *v *= self.reg_z_scale;
        }

        // FiLM modulation conditioned on [z_regime (16), raw xctx[24..32] (8)]
        let mut film_in = [0.0f32; 24];
        film_in[0..16].copy_from_slice(&z_regime);
        film_in[16..24].copy_from_slice(&xctx[24..32]);
        let film_hid = self.film1_b.len(); // 48
        let mut film_h = vec![0.0f32; film_hid];
        linear_row_f32(
            &film_in,
            &self.film1_wt,
            Some(&self.film1_b),
            24,
            film_hid,
            &mut film_h,
        );
        for v in film_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let flat_dim = 5 * d; // 220
        let mut film_gb = vec![0.0f32; 2 * flat_dim];
        linear_row_f32(
            &film_h,
            &self.film2_wt,
            Some(&self.film2_b),
            film_hid,
            2 * flat_dim,
            &mut film_gb,
        );
        let mut tr_in = vec![0.0f32; flat_dim + 16];
        for i in 0..flat_dim {
            tr_in[i] = flat[i] * (1.0 + film_gb[i]) + film_gb[flat_dim + i];
        }
        tr_in[flat_dim..flat_dim + 16].copy_from_slice(&z_regime);

        // Trunk (236 -> 112 -> 64)
        let tr_hid = self.tr1_b.len(); // 112
        let mut tr_pre1 = vec![0.0f32; tr_hid];
        linear_row_f32(
            &tr_in,
            &self.tr1_wt,
            Some(&self.tr1_b),
            flat_dim + 16,
            tr_hid,
            &mut tr_pre1,
        );
        let mut tr_h = vec![0.0f32; tr_hid];
        layernorm_f32(&tr_pre1, &self.tr_norm1_w, &self.tr_norm1_b, 1e-5, &mut tr_h);
        for v in tr_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut tr_pre2 = [0.0f32; 64];
        linear_row_f32(&tr_h, &self.tr2_wt, Some(&self.tr2_b), tr_hid, 64, &mut tr_pre2);
        let mut z_meso = [0.0f32; 64];
        layernorm_f32(&tr_pre2, &self.tr_norm2_w, &self.tr_norm2_b, 1e-5, &mut z_meso);

        // Head FiLM (16 -> 128)
        let mut h_gb = [0.0f32; 128];
        linear_row_f32(&z_regime, &self.head_film_wt, Some(&self.head_film_b), 16, 128, &mut h_gb);
        let mut h = [0.0f32; 64];
        for i in 0..64 {
            h[i] = silu_f32(z_meso[i]) * (1.0 + h_gb[i]) + h_gb[64 + i];
        }

        let mut h_vol = [0.0f32; 67];
        h_vol[0..64].copy_from_slice(&h);
        h_vol[64] = (atr15_bps / 25.0).ln();
        h_vol[65] = x15_last[16].clamp(-0.8, 3.0);
        h_vol[66] = xctx[31];

        // Head 1: Heteroscedastic Student-t
        let head_hid = self.ret_fc1_b.len(); // 48
        let mut ret_h = vec![0.0f32; head_hid];
        linear_row_f32(&h_vol, &self.ret_fc1_wt, Some(&self.ret_fc1_b), 67, head_hid, &mut ret_h);
        for v in ret_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut ret_raw = [0.0f32; 8];
        linear_row_f32(&ret_h, &self.ret_fc2_wt, Some(&self.ret_fc2_b), head_hid, 8, &mut ret_raw);
        let mut mu_ret_bps = [0.0f32; 4];
        let mut sigma_ret_bps = [0.0f32; 4];
        let mut z_edge_h = [0.0f32; 4];
        for j in 0..4 {
            mu_ret_bps[j] = ret_raw[j];
            let raw_log_sigma = ret_raw[4 + j] * 2.0 + 0.55 * atr_scale[j];
            let sig = (softplus_f32(raw_log_sigma) + self.sigma_min_bps)
                .clamp(self.sigma_min_bps, self.sigma_max_bps);
            sigma_ret_bps[j] = sig;
            z_edge_h[j] = mu_ret_bps[j] / sig.max(1e-6);
        }

        // Head 2: Quantiles + Calibrated Liq Hazard
        let risk_hid = self.risk_fc1_b.len(); // 48
        let mut risk_h = vec![0.0f32; risk_hid];
        linear_row_f32(
            &h_vol,
            &self.risk_fc1_wt,
            Some(&self.risk_fc1_b),
            67,
            risk_hid,
            &mut risk_h,
        );
        for v in risk_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut rr = [0.0f32; 32];
        linear_row_f32(&risk_h, &self.risk_fc2_wt, Some(&self.risk_fc2_b), risk_hid, 32, &mut rr);

        let mut up_q50_bps = [0.0f32; 4];
        let mut up_q80_bps = [0.0f32; 4];
        let mut dn_q50_bps = [0.0f32; 4];
        let mut dn_q80_bps = [0.0f32; 4];
        let mut raw_liq_logits = [[0.0f32; 4]; 4];

        for j in 0..4 {
            let log1p_atr_prior = (0.60f32 * atr_scale[j]).ln_1p();
            let l_uq50 = (log1p_atr_prior + rr[j]).clamp(0.0, self.log1p_exc_max);
            let l_uq80 = (l_uq50 + softplus_f32(rr[4 + j])).clamp(0.0, self.log1p_exc_max);
            let l_dq50 = (log1p_atr_prior + rr[8 + j]).clamp(0.0, self.log1p_exc_max);
            let l_dq80 = (l_dq50 + softplus_f32(rr[12 + j])).clamp(0.0, self.log1p_exc_max);

            up_q50_bps[j] = l_uq50.exp_m1();
            up_q80_bps[j] = l_uq80.exp_m1();
            dn_q50_bps[j] = l_dq50.exp_m1();
            dn_q80_bps[j] = l_dq80.exp_m1();

            let vp100 = 2.0f32 * (atr_scale[j] / 55.0f32).clamp(0.15, 6.0).ln();
            let vp50 = 2.0f32 * (atr_scale[j] / 110.0f32).clamp(0.15, 6.0).ln();
            let base = 16 + j * 4;
            raw_liq_logits[j] = [
                rr[base] + vp100,
                rr[base + 1] + vp100,
                rr[base + 2] + vp50,
                rr[base + 3] + vp50,
            ];
        }

        let mut raw_log_t = [0.0f32; 1];
        linear_row_f32(
            &z_regime,
            &self.liq_temp_wt,
            Some(&self.liq_temp_b),
            16,
            1,
            &mut raw_log_t,
        );
        let liq_temp =
            f64::from(raw_log_t[0].clamp(self.log_temp_min, self.log_temp_max)).exp() as f32;
        let mut liq_bias = [0.0f32; 4];
        linear_row_f32(
            &z_regime,
            &self.liq_bias_wt,
            Some(&self.liq_bias_b),
            16,
            4,
            &mut liq_bias,
        );
        for v in liq_bias.iter_mut() {
            *v = v.clamp(-self.liq_bias_clip, self.liq_bias_clip);
        }

        let mut pred_liq_logits = [[0.0f32; 4]; 4];
        let mut liq_probs = [[0.0f32; 4]; 4];
        for j in 0..4 {
            for col in 0..4 {
                let lg = (raw_liq_logits[j][col] + liq_bias[col]) / liq_temp;
                pred_liq_logits[j][col] = lg;
                liq_probs[j][col] = sigmoid_f32(lg);
            }
        }

        // Head 3: Extreme Toxic-Flow Breakout Logits
        let tox_hid = self.tox_fc1_b.len(); // 32
        let mut tox_h = vec![0.0f32; tox_hid];
        linear_row_f32(&h, &self.tox_fc1_wt, Some(&self.tox_fc1_b), 64, tox_hid, &mut tox_h);
        for v in tox_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut pred_toxic_logits = [0.0f32; 2];
        linear_row_f32(
            &tox_h,
            &self.tox_fc2_wt,
            Some(&self.tox_fc2_b),
            tox_hid,
            2,
            &mut pred_toxic_logits,
        );
        let p_tox = [
            sigmoid_f32(pred_toxic_logits[0]),
            sigmoid_f32(pred_toxic_logits[1]),
        ];

        MesoStep4Output {
            z_regime,
            z_meso,
            mu_ret_bps,
            sigma_ret_bps,
            z_edge_h,
            up_q50_bps,
            up_q80_bps,
            dn_q50_bps,
            dn_q80_bps,
            pred_liq_logits,
            pred_toxic_logits,
            p_liq50_1h: [liq_probs[2][2], liq_probs[2][3]],
            p_liq50_3h: [liq_probs[3][2], liq_probs[3][3]],
            p_liq100_1h: [liq_probs[2][0], liq_probs[2][1]],
            p_tox,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ComputedMeso5mPacket {
    pub t_dec_ms: i64,
    pub atr15_bps: f32,
    pub out: MesoStep4Output,
}

fn searchsorted_right(sorted: &[i64], target: i64) -> isize {
    let idx = sorted.partition_point(|&x| x <= target);
    (idx as isize) - 1
}

/// Strictly causal 5m MesoFM v2 Step 4 packet pipeline in pure Rust (exact mirror of
/// `compute_symbol_5m_packets_numpy`).
pub fn compute_symbol_5m_packets(
    meso_model: &MesoFMV2Step4,
    raw_1m: &Raw1mCandles,
    symbol: &str,
    fee_rt_bps: f64,
    min_t_dec_ms: Option<i64>,
    max_t_dec_ms: Option<i64>,
) -> Result<Vec<ComputedMeso5mPacket>, String> {
    let bars_1m = prepare_1m_arrays(raw_1m, 5);
    let bars_3m = resample_from_1m(&bars_1m, 3);
    let bars_5m = resample_from_1m(&bars_1m, 5);
    let bars_15m = resample_from_1m(&bars_1m, 15);
    let bars_60m = resample_from_1m(&bars_1m, 60);

    let run_smc = |b: &PreparedTfBars, tf_min: i32| -> (Vec<f32>, Vec<f32>) {
        let n = b.ts.len();
        let mut feat = vec![0.0f32; n * N_TF_FEAT_STEP2];
        let mut atr = vec![0.0f32; n];
        if n > 0 {
            compute_tf_features_v2_step2(
                &b.o,
                &b.h,
                &b.l,
                &b.c,
                &b.v,
                &b.qv,
                &b.tbv,
                &b.tcnt,
                b.has_tcnt,
                tf_min,
                &mut feat,
                &mut atr,
            );
        }
        (feat, atr)
    };

    let (feat1, atr1) = run_smc(&bars_1m, 1);
    let (feat3, atr3) = run_smc(&bars_3m, 3);
    let (feat5, atr5) = run_smc(&bars_5m, 5);
    let (feat15, atr15) = run_smc(&bars_15m, 15);
    let (feat60, atr60) = run_smc(&bars_60m, 60);

    if bars_5m.close_ts.is_empty() {
        return Err(format!("No complete {CLOCK_MIN_V2}m bars for {symbol}"));
    }

    let l1 = meso_model.enc_1m.seq_len as isize; // 15
    let l3 = meso_model.enc_3m.seq_len as isize; // 10
    let l5 = meso_model.enc_5m.seq_len as isize; // 12
    let l15 = meso_model.enc_15m.seq_len as isize; // 24

    let mut t_dec_v = Vec::new();
    let mut i1_v = Vec::new();
    let mut i3_v = Vec::new();
    let mut i5_v = Vec::new();
    let mut i15_v = Vec::new();
    let mut i60_v = Vec::new();

    for &td in &bars_5m.close_ts {
        let idx1 = searchsorted_right(&bars_1m.close_ts, td);
        let idx3 = searchsorted_right(&bars_3m.close_ts, td);
        let idx5 = searchsorted_right(&bars_5m.close_ts, td);
        let idx15 = searchsorted_right(&bars_15m.close_ts, td);
        let idx60 = searchsorted_right(&bars_60m.close_ts, td);

        if idx1 < l1 - 1
            || idx3 < l3 - 1
            || idx5 < l5 - 1
            || idx15 < l15 - 1
            || idx60 < 7
        {
            continue;
        }
        let u1 = idx1 as usize;
        let u3 = idx3 as usize;
        let u5 = idx5 as usize;
        let u15 = idx15 as usize;
        let u60 = idx60 as usize;

        let fresh = bars_1m.close_ts[u1] == td
            && (td - bars_3m.close_ts[u3]) < 3 * ONE_MIN_MS
            && (td - bars_5m.close_ts[u5]) < 5 * ONE_MIN_MS
            && (td - bars_15m.close_ts[u15]) < 15 * ONE_MIN_MS
            && (td - bars_60m.close_ts[u60]) < 60 * ONE_MIN_MS;
        if fresh {
            t_dec_v.push(td);
            i1_v.push(u1);
            i3_v.push(u3);
            i5_v.push(u5);
            i15_v.push(u15);
            i60_v.push(u60);
        }
    }

    let m_all = t_dec_v.len();
    if m_all == 0 {
        return Err(format!("No aligned 5m bars for {symbol}"));
    }

    let a15_all: Vec<f32> = i15_v.iter().map(|&u| atr15[u]).collect();
    let ofi15_bar: Vec<f32> = (0..bars_15m.c.len())
        .map(|u| feat15[u * N_TF_FEAT_STEP2])
        .collect();
    let mut x_regime_all = vec![0.0f32; m_all * N_REGIME_FEAT_STEP3];
    compute_regime_features_v2_step3(
        &bars_1m.h,
        &bars_1m.l,
        &bars_1m.c,
        &bars_1m.v,
        &bars_1m.qv,
        &bars_5m.o,
        &bars_5m.h,
        &bars_5m.l,
        &bars_5m.c,
        &bars_5m.qv,
        &bars_15m.c,
        &ofi15_bar,
        &t_dec_v,
        &i1_v,
        &i5_v,
        &i15_v,
        &a15_all,
        fee_rt_bps,
        &mut x_regime_all,
    );

    let mut sel_indices = Vec::new();
    for (k, &td) in t_dec_v.iter().enumerate() {
        if let Some(lo) = min_t_dec_ms {
            if td < lo {
                continue;
            }
        }
        if let Some(hi) = max_t_dec_ms {
            if td > hi {
                continue;
            }
        }
        sel_indices.push(k);
    }
    if sel_indices.is_empty() {
        return Err(format!(
            "No valid 5m MesoFM decision bars in requested range for {symbol}"
        ));
    }

    let t_sel: Vec<i64> = sel_indices.iter().map(|&k| t_dec_v[k]).collect();
    let clock_feats = compute_clock_features(&t_sel, fee_rt_bps);

    let sqrt15 = 15.0f64.sqrt() as f32;
    let sqrt5 = 5.0f64.sqrt() as f32;
    let sqrt3 = 3.0f64.sqrt() as f32;

    let mut packets = Vec::with_capacity(sel_indices.len());
    for (out_idx, &k) in sel_indices.iter().enumerate() {
        let u1 = i1_v[k];
        let u3 = i3_v[k];
        let u5 = i5_v[k];
        let u15 = i15_v[k];
        let u60 = i60_v[k];
        assert!(bars_1m.close_ts[u1] <= t_dec_v[k]);

        let f1 = &feat1[u1 * N_TF_FEAT_STEP2..(u1 + 1) * N_TF_FEAT_STEP2];
        let f3 = &feat3[u3 * N_TF_FEAT_STEP2..(u3 + 1) * N_TF_FEAT_STEP2];
        let f5 = &feat5[u5 * N_TF_FEAT_STEP2..(u5 + 1) * N_TF_FEAT_STEP2];
        let f15 = &feat15[u15 * N_TF_FEAT_STEP2..(u15 + 1) * N_TF_FEAT_STEP2];
        let f60 = &feat60[u60 * N_TF_FEAT_STEP2..(u60 + 1) * N_TF_FEAT_STEP2];

        let a1 = atr1[u1];
        let a3 = atr3[u3];
        let a5 = atr5[u5];
        let a15 = a15_all[k];
        let a60 = atr60[u60];
        let denom15 = a15.max(0.5);
        let denom60 = a60.max(0.5);

        let mut x_ctx = [0.0f32; N_CTX_FEAT_STEP2];
        x_ctx[0] = f60[11];
        x_ctx[1] = f60[12];
        x_ctx[2] = f60[4];
        x_ctx[3] = f60[5];
        x_ctx[4] = f60[6];
        x_ctx[5] = f60[0];
        x_ctx[6] = f1[0] - f15[0];
        x_ctx[7] = f3[0] - f15[0];
        x_ctx[8] = f5[0] - f15[0];
        x_ctx[9] = f5[1] - f15[1];
        x_ctx[10] = f5[13] - f15[13];
        x_ctx[11] = f5[4] - f15[4];
        x_ctx[12] = ((a1 * sqrt15) / denom15 - 1.0).clamp(-0.9, 3.0);
        x_ctx[13] = ((a3 * sqrt5) / denom15 - 1.0).clamp(-0.9, 3.0);
        x_ctx[14] = ((a5 * sqrt3) / denom15 - 1.0).clamp(-0.9, 3.0);
        x_ctx[15] = ((a15 * 2.0) / denom60 - 1.0).clamp(-0.9, 3.0);
        x_ctx[16..24].copy_from_slice(&f60[26..34]);
        x_ctx[24..32].copy_from_slice(&clock_feats[out_idx]);

        let s1_len = meso_model.enc_1m.seq_len;
        let s3_len = meso_model.enc_3m.seq_len;
        let s5_len = meso_model.enc_5m.seq_len;
        let s15_len = meso_model.enc_15m.seq_len;

        let x1 = &feat1[(u1 + 1 - s1_len) * N_TF_FEAT_STEP2..(u1 + 1) * N_TF_FEAT_STEP2];
        let x3 = &feat3[(u3 + 1 - s3_len) * N_TF_FEAT_STEP2..(u3 + 1) * N_TF_FEAT_STEP2];
        let x5 = &feat5[(u5 + 1 - s5_len) * N_TF_FEAT_STEP2..(u5 + 1) * N_TF_FEAT_STEP2];
        let x15 = &feat15[(u15 + 1 - s15_len) * N_TF_FEAT_STEP2..(u15 + 1) * N_TF_FEAT_STEP2];

        let mut xreg = [0.0f32; N_REGIME_FEAT_STEP3];
        xreg.copy_from_slice(
            &x_regime_all[k * N_REGIME_FEAT_STEP3..(k + 1) * N_REGIME_FEAT_STEP3],
        );

        let out = meso_model.forward_one(x1, x3, x5, x15, &x_ctx, &xreg);
        packets.push(ComputedMeso5mPacket {
            t_dec_ms: t_dec_v[k],
            atr15_bps: a15,
            out,
        });
    }

    Ok(packets)
}

// ---------------------------------------------------------------------------
// 2. MicroFMSnipedV4R2 (CT-GatedSSM + Slow FiLM + Taker Head)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MicroFMSnipedV4R2 {
    pub f_med: [f32; MICRO_FAST_DIM],
    pub f_iqr: [f32; MICRO_FAST_DIM],
    pub s_med: [f32; MICRO_SLOW_DIM],
    pub s_iqr: [f32; MICRO_SLOW_DIM],
    pub p_th_base: f64,
    pub seq_len: usize,
    pub margin_base: f64,
    sv_lin_wt: Vec<f32>, // (24, 64)
    sv_lin_b: Vec<f32>,  // (64)
    sv_ln_w: Vec<f32>,   // (64)
    sv_ln_b: Vec<f32>,   // (64)
    l1_w_fused_t: Vec<f32>, // (64, 384)
    l1_ws_b: Vec<f32>,      // (128)
    l1_log_tau_base: Vec<f32>, // (128)
    inter_wt: Vec<f32>,     // (128, 40)
    inter_b: Vec<f32>,      // (40)
    l2_w_fused_t: Vec<f32>, // (40, 384)
    l2_ws_b: Vec<f32>,      // (128)
    l2_log_tau_base: Vec<f32>, // (128)
    sf0_wt: Vec<f32>,       // (6, 64)
    sf0_b: Vec<f32>,        // (64)
    sf2_wt: Vec<f32>,       // (64, 256)
    sf2_b: Vec<f32>,        // (256)
    th_ln_w: Vec<f32>,      // (134)
    th_ln_b: Vec<f32>,      // (134)
    th1_wt: Vec<f32>,       // (134, 64)
    th1_b: Vec<f32>,        // (64)
    th4_wt: Vec<f32>,       // (64, 3)
    th4_b: Vec<f32>,        // (3)
}

#[derive(Debug, Clone)]
pub struct Micro1HzEval {
    pub probs: [f32; 3],
    pub logits: [f32; 3],
    pub h2_penult: [f32; H2_PENULT_DIM],
    pub telem: Micro1HzTelemetry,
}

impl MicroFMSnipedV4R2 {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let fuse_ssm = |wg_k: &str, ws_k: &str, wt_k: &str, in_d: usize| -> Result<Vec<f32>, NpzError> {
            let (_, wg) = z.get_f32(wg_k)?;
            let (_, ws) = z.get_f32(ws_k)?;
            let (_, wt) = z.get_f32(wt_k)?;
            let mut cat = Vec::with_capacity(384 * in_d);
            cat.extend_from_slice(wg);
            cat.extend_from_slice(ws);
            cat.extend_from_slice(wt);
            Ok(transpose_2d_f32(&cat, 384, in_d))
        };

        Ok(Self {
            f_med: copy_fixed(z, "micro__f_med")?,
            f_iqr: copy_fixed(z, "micro__f_iqr")?,
            s_med: copy_fixed(z, "micro__s_med")?,
            s_iqr: copy_fixed(z, "micro__s_iqr")?,
            p_th_base: z.get_scalar_f64("micro__p_th_q90")?,
            seq_len: z.get_scalar_i64("micro__seq_len")? as usize,
            margin_base: 0.05,
            sv_lin_wt: load_weight_transposed(z, "micro__sv_adapter.0.weight")?.2,
            sv_lin_b: load_vec_f32(z, "micro__sv_adapter.0.bias")?,
            sv_ln_w: load_vec_f32(z, "micro__sv_adapter.1.weight")?,
            sv_ln_b: load_vec_f32(z, "micro__sv_adapter.1.bias")?,
            l1_w_fused_t: fuse_ssm(
                "micro__layer1.w_g.weight",
                "micro__layer1.w_s.weight",
                "micro__layer1.w_tau.weight",
                64,
            )?,
            l1_ws_b: load_vec_f32(z, "micro__layer1.w_s.bias")?,
            l1_log_tau_base: load_vec_f32(z, "micro__layer1.log_tau_base")?,
            inter_wt: load_weight_transposed(z, "micro__inter_proj.weight")?.2,
            inter_b: load_vec_f32(z, "micro__inter_proj.bias")?,
            l2_w_fused_t: fuse_ssm(
                "micro__layer2.w_g.weight",
                "micro__layer2.w_s.weight",
                "micro__layer2.w_tau.weight",
                40,
            )?,
            l2_ws_b: load_vec_f32(z, "micro__layer2.w_s.bias")?,
            l2_log_tau_base: load_vec_f32(z, "micro__layer2.log_tau_base")?,
            sf0_wt: load_weight_transposed(z, "micro__slow_film.0.weight")?.2,
            sf0_b: load_vec_f32(z, "micro__slow_film.0.bias")?,
            sf2_wt: load_weight_transposed(z, "micro__slow_film.2.weight")?.2,
            sf2_b: load_vec_f32(z, "micro__slow_film.2.bias")?,
            th_ln_w: load_vec_f32(z, "micro__taker_head.0.weight")?,
            th_ln_b: load_vec_f32(z, "micro__taker_head.0.bias")?,
            th1_wt: load_weight_transposed(z, "micro__taker_head.1.weight")?.2,
            th1_b: load_vec_f32(z, "micro__taker_head.1.bias")?,
            th4_wt: load_weight_transposed(z, "micro__taker_head.4.weight")?.2,
            th4_b: load_vec_f32(z, "micro__taker_head.4.bias")?,
        })
    }

    /// Zero-heap-allocation stack-resident forward pass on scaled `(xf [32*24], xs [6])`.
    pub fn forward_one(
        &self,
        xf: &[f32; MICRO_SEQ_LEN * MICRO_FAST_DIM],
        xs: &[f32; MICRO_SLOW_DIM],
    ) -> ([f32; H2_PENULT_DIM], [f32; 3], [f32; 3]) {
        let mut z_pre_seq = [0.0f32; 32 * 64];
        let mut z_seq = [0.0f32; 32 * 64];
        sgemm_32_f32(xf, &self.sv_lin_wt, Some(&self.sv_lin_b), 24, 64, &mut z_pre_seq);
        for t in 0..32 {
            let zt = &mut z_seq[t * 64..(t + 1) * 64];
            layernorm_f32(
                &z_pre_seq[t * 64..(t + 1) * 64],
                &self.sv_ln_w,
                &self.sv_ln_b,
                1e-5,
                zt,
            );
            for v in zt.iter_mut() {
                *v = gelu_f32(*v);
            }
        }

        let mut p1_seq = [0.0f32; 32 * 384];
        sgemm_32_f32(&z_seq, &self.l1_w_fused_t, None, 64, 384, &mut p1_seq);
        let mut h1_state = [0.0f32; 128];
        let mut h1_seq = [0.0f32; 32 * 128];
        for t in 0..32 {
            let p1 = &p1_seq[t * 384..(t + 1) * 384];
            let dst = &mut h1_seq[t * 128..(t + 1) * 128];
            for j in 0..128 {
                let g = sigmoid_f32(p1[j]);
                let s = (p1[128 + j] + self.l1_ws_b[j]).tanh();
                let tau = softplus_f32(self.l1_log_tau_base[j] + p1[256 + j]) + 1e-3f32;
                let alpha = (-1.0f32 / tau).exp();
                let hn = alpha * h1_state[j] + (1.0 - alpha) * (g * s);
                h1_state[j] = hn;
                dst[j] = hn;
            }
        }

        let mut m1_seq = [0.0f32; 32 * 40];
        sgemm_32_f32(&h1_seq, &self.inter_wt, Some(&self.inter_b), 128, 40, &mut m1_seq);
        for v in m1_seq.iter_mut() {
            *v = gelu_f32(*v);
        }

        let mut p2_seq = [0.0f32; 32 * 384];
        sgemm_32_f32(&m1_seq, &self.l2_w_fused_t, None, 40, 384, &mut p2_seq);
        let mut h2_state = [0.0f32; 128];
        for t in 0..32 {
            let p2 = &p2_seq[t * 384..(t + 1) * 384];
            for j in 0..128 {
                let g = sigmoid_f32(p2[j]);
                let s = (p2[128 + j] + self.l2_ws_b[j]).tanh();
                let tau = softplus_f32(self.l2_log_tau_base[j] + p2[256 + j]) + 1e-3f32;
                let alpha = (-1.0f32 / tau).exp();
                h2_state[j] = alpha * h2_state[j] + (1.0 - alpha) * (g * s);
            }
        }

        let mut sf_h = [0.0f32; 64];
        linear_row_f32(xs, &self.sf0_wt, Some(&self.sf0_b), 6, 64, &mut sf_h);
        for v in sf_h.iter_mut() {
            *v = gelu_f32(*v);
        }
        let mut gb = [0.0f32; 256];
        linear_row_f32(&sf_h, &self.sf2_wt, Some(&self.sf2_b), 64, 256, &mut gb);

        let mut cat_in = [0.0f32; 134];
        for j in 0..128 {
            cat_in[j] = h2_state[j] * (1.0 + 0.25 * gb[j].tanh()) + 0.25 * gb[128 + j];
        }
        cat_in[128..134].copy_from_slice(xs);

        let mut cat_ln = [0.0f32; 134];
        layernorm_f32(&cat_in, &self.th_ln_w, &self.th_ln_b, 1e-5, &mut cat_ln);

        let mut h2_penult = [0.0f32; 64];
        linear_row_f32(&cat_ln, &self.th1_wt, Some(&self.th1_b), 134, 64, &mut h2_penult);
        for v in h2_penult.iter_mut() {
            *v = gelu_f32(*v);
        }

        let mut logits = [0.0f32; 3];
        linear_row_f32(&h2_penult, &self.th4_wt, Some(&self.th4_b), 64, 3, &mut logits);
        let mut probs = [0.0f32; 3];
        softmax_f32(&logits, &mut probs);

        (h2_penult, logits, probs)
    }

    /// Fused 1Hz MicroFM feature extraction + CT-GatedSSM inference (zero heap allocation).
    pub fn infer_1hz(&self, bars: &[BarRow13]) -> Option<Micro1HzEval> {
        let mut xf = [0.0f32; MICRO_SEQ_LEN * MICRO_FAST_DIM];
        let mut xs = [0.0f32; MICRO_SLOW_DIM];
        let telem = extract_micro_1hz_scaled(
            bars,
            &self.f_med,
            &self.f_iqr,
            &self.s_med,
            &self.s_iqr,
            &mut xf,
            &mut xs,
        )?;
        let (h2_penult, logits, probs) = self.forward_one(&xf, &xs);
        Some(Micro1HzEval {
            probs,
            logits,
            h2_penult,
            telem,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. MesoLifecycleQSocket (`mesofm_microfm_socket_v1.pt`, 4,182 params)
// ---------------------------------------------------------------------------

#[inline]
pub fn sanitize_lc16_zero_group_id(lc16: &[f32; LC16_DIM]) -> [f32; LC16_DIM] {
    let mut out = *lc16;
    out[10] = 0.0;
    out[11] = 0.0;
    out[12] = 0.0;
    out
}

#[derive(Debug, Clone)]
pub struct MesoQSocketV1 {
    pub h2_dim: usize,
    pub lc_dim: usize,
    pub meso_dim: usize,
    pub clip_margin: f32,
    pub base_leverage: f32,
    d_dir: usize,
    d_reg: usize,
    d_meso_p: usize,
    d_fc1: usize,
    d_fc2: usize,
    proj_dir_w: Vec<f32>,
    proj_reg_w: Vec<f32>,
    proj_reg_b: Vec<f32>,
    proj_meso_w: Vec<f32>,
    proj_meso_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ah_w: Vec<f32>,
    ah_b: Vec<f32>,
    skip_w: Vec<f32>,
    skip_b: Vec<f32>,
    non_close_mask: [f32; NUM_ACTIONS],
    action_prior: [f32; NUM_ACTIONS],
}

impl MesoQSocketV1 {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let acfg: Value = serde_json::from_str(z.get_str("msock1__arch_config_json")?).map_err(
            |err| NpzError::Npy {
                name: "msock1__arch_config_json".to_string(),
                reason: err.to_string(),
            },
        )?;
        let (_, d_dir, proj_dir_w) = load_weight_transposed(z, "msock1__proj_dir.weight")?;
        let (_, d_reg, proj_reg_w) = load_weight_transposed(z, "msock1__proj_reg.weight")?;
        let proj_reg_b = load_vec_f32(z, "msock1__proj_reg.bias")?;
        let (_, d_meso_p, proj_meso_w) = load_weight_transposed(z, "msock1__proj_meso.weight")?;
        let proj_meso_b = load_vec_f32(z, "msock1__proj_meso.bias")?;
        let (_, d_fc1, fc1_w) = load_weight_transposed(z, "msock1__fc1.weight")?;
        let fc1_b = load_vec_f32(z, "msock1__fc1.bias")?;
        let (_, d_fc2, fc2_w) = load_weight_transposed(z, "msock1__fc2.weight")?;
        let fc2_b = load_vec_f32(z, "msock1__fc2.bias")?;
        let (_, _, ah_w) = load_weight_transposed(z, "msock1__adv_head.weight")?;
        let ah_b = load_vec_f32(z, "msock1__adv_head.bias")?;
        let (_, _, skip_w) = load_weight_transposed(z, "msock1__skip_head.weight")?;
        let skip_b = load_vec_f32(z, "msock1__skip_head.bias")?;

        Ok(Self {
            h2_dim: acfg["h2_dim"].as_u64().unwrap_or(64) as usize,
            lc_dim: acfg["lc_dim"].as_u64().unwrap_or(16) as usize,
            meso_dim: acfg["meso_dim"].as_u64().unwrap_or(8) as usize,
            clip_margin: acfg["clip_margin"].as_f64().unwrap_or(10.0) as f32,
            base_leverage: acfg["base_leverage"].as_f64().unwrap_or(100.0) as f32,
            d_dir,
            d_reg,
            d_meso_p,
            d_fc1,
            d_fc2,
            proj_dir_w,
            proj_reg_w,
            proj_reg_b,
            proj_meso_w,
            proj_meso_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            ah_w,
            ah_b,
            skip_w,
            skip_b,
            non_close_mask: copy_fixed(z, "msock1__non_close_mask")?,
            action_prior: copy_fixed(z, "msock1__action_prior")?,
        })
    }

    pub fn predict_one_from_h2(
        &self,
        h2_64: &[f32; H2_PENULT_DIM],
        lc_16_in: &[f32; LC16_DIM],
        meso_8: &[f32; MESO_SUMMARY_8_DIM],
    ) -> [f32; NUM_ACTIONS] {
        let lc = sanitize_lc16_zero_group_id(lc_16_in);
        let side = lc[0];

        let u_total = self.d_dir + self.d_reg + 16 + self.d_meso_p + 8;
        let mut u = vec![0.0f32; u_total];
        let mut off = 0usize;

        linear_row_f32(h2_64, &self.proj_dir_w, None, 64, self.d_dir, &mut u[off..off + self.d_dir]);
        for v in &mut u[off..off + self.d_dir] {
            *v = side * v.tanh();
        }
        off += self.d_dir;

        linear_row_f32(
            h2_64,
            &self.proj_reg_w,
            Some(&self.proj_reg_b),
            64,
            self.d_reg,
            &mut u[off..off + self.d_reg],
        );
        for v in &mut u[off..off + self.d_reg] {
            *v = gelu_f32(*v);
        }
        off += self.d_reg;

        u[off..off + 16].copy_from_slice(&lc);
        off += 16;

        linear_row_f32(
            meso_8,
            &self.proj_meso_w,
            Some(&self.proj_meso_b),
            8,
            self.d_meso_p,
            &mut u[off..off + self.d_meso_p],
        );
        for v in &mut u[off..off + self.d_meso_p] {
            *v = gelu_f32(*v);
        }
        off += self.d_meso_p;

        u[off..off + 8].copy_from_slice(meso_8);

        let mut h1 = vec![0.0f32; self.d_fc1];
        linear_row_f32(&u, &self.fc1_w, Some(&self.fc1_b), u_total, self.d_fc1, &mut h1);
        for v in h1.iter_mut() {
            *v = gelu_f32(*v);
        }

        let mut h2 = vec![0.0f32; self.d_fc2];
        linear_row_f32(&h1, &self.fc2_w, Some(&self.fc2_b), self.d_fc1, self.d_fc2, &mut h2);
        for v in h2.iter_mut() {
            *v = gelu_f32(*v);
        }

        let mut skip_in = [0.0f32; 24];
        skip_in[0..16].copy_from_slice(&lc);
        skip_in[16..24].copy_from_slice(meso_8);

        let mut ah_out = [0.0f32; NUM_ACTIONS];
        let mut sk_out = [0.0f32; NUM_ACTIONS];
        linear_row_f32(&h2, &self.ah_w, Some(&self.ah_b), self.d_fc2, NUM_ACTIONS, &mut ah_out);
        linear_row_f32(&skip_in, &self.skip_w, Some(&self.skip_b), 24, NUM_ACTIONS, &mut sk_out);

        let stacks = lc[6] * 5.0;
        let fee_bp = lc[7] * 2.0;
        let init_m = self.clip_margin * stacks;
        let q_anchor = lc[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4);

        let mut q_out = [0.0f32; NUM_ACTIONS];
        for a in 0..NUM_ACTIONS {
            let raw_adv = ah_out[a] + sk_out[a] + self.action_prior[a];
            let adv_roe = raw_adv * self.non_close_mask[a];
            q_out[a] = q_anchor + init_m * adv_roe;
        }
        q_out
    }
}

// ---------------------------------------------------------------------------
// 4. LifecycleQSocketV2 (`microfm_lifecycle_q_v2.pt`, 4,634 params, true Group C `lc16`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LifecycleQSocketV2 {
    pub h2_dim: usize,
    pub lc_dim: usize,
    pub clip_margin: f32,
    pub base_leverage: f32,
    d_dir: usize,
    d_reg: usize,
    d_fc1: usize,
    d_fc2: usize,
    proj_dir_w: Vec<f32>,
    proj_reg_w: Vec<f32>,
    proj_reg_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ah_w: Vec<f32>,
    ah_b: Vec<f32>,
    skip_w: Vec<f32>,
    skip_b: Vec<f32>,
    non_close_mask: [f32; NUM_ACTIONS],
    action_prior: [f32; NUM_ACTIONS],
}

impl LifecycleQSocketV2 {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let acfg: Value = serde_json::from_str(z.get_str("qsock2__arch_config_json")?).map_err(
            |err| NpzError::Npy {
                name: "qsock2__arch_config_json".to_string(),
                reason: err.to_string(),
            },
        )?;
        let (_, d_dir, proj_dir_w) = load_weight_transposed(z, "qsock2__proj_dir.weight")?;
        let (_, d_reg, proj_reg_w) = load_weight_transposed(z, "qsock2__proj_reg.weight")?;
        let proj_reg_b = load_vec_f32(z, "qsock2__proj_reg.bias")?;
        let (_, d_fc1, fc1_w) = load_weight_transposed(z, "qsock2__fc1.weight")?;
        let fc1_b = load_vec_f32(z, "qsock2__fc1.bias")?;
        let (_, d_fc2, fc2_w) = load_weight_transposed(z, "qsock2__fc2.weight")?;
        let fc2_b = load_vec_f32(z, "qsock2__fc2.bias")?;
        let (_, _, ah_w) = load_weight_transposed(z, "qsock2__adv_head.weight")?;
        let ah_b = load_vec_f32(z, "qsock2__adv_head.bias")?;
        let (_, _, skip_w) = load_weight_transposed(z, "qsock2__lc_skip.weight")?;
        let skip_b = load_vec_f32(z, "qsock2__lc_skip.bias")?;

        Ok(Self {
            h2_dim: acfg["h2_dim"].as_u64().unwrap_or(64) as usize,
            lc_dim: acfg["lc_dim"].as_u64().unwrap_or(16) as usize,
            clip_margin: acfg["clip_margin"].as_f64().unwrap_or(10.0) as f32,
            base_leverage: acfg["base_leverage"].as_f64().unwrap_or(100.0) as f32,
            d_dir,
            d_reg,
            d_fc1,
            d_fc2,
            proj_dir_w,
            proj_reg_w,
            proj_reg_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            ah_w,
            ah_b,
            skip_w,
            skip_b,
            non_close_mask: copy_fixed(z, "qsock2__non_close_mask")?,
            action_prior: copy_fixed(z, "qsock2__action_prior")?,
        })
    }

    pub fn predict_one_from_h2(
        &self,
        h2_64: &[f32; H2_PENULT_DIM],
        lc_16: &[f32; LC16_DIM],
    ) -> [f32; NUM_ACTIONS] {
        let side = lc_16[0];
        let u_total = self.d_dir + self.d_reg + 16; // 16 + 16 + 16 = 48
        let mut u = [0.0f32; 64];
        let mut off = 0usize;

        linear_row_f32(h2_64, &self.proj_dir_w, None, 64, self.d_dir, &mut u[off..off + self.d_dir]);
        for v in &mut u[off..off + self.d_dir] {
            *v = side * v.tanh();
        }
        off += self.d_dir;

        linear_row_f32(
            h2_64,
            &self.proj_reg_w,
            Some(&self.proj_reg_b),
            64,
            self.d_reg,
            &mut u[off..off + self.d_reg],
        );
        for v in &mut u[off..off + self.d_reg] {
            *v = gelu_f32(*v);
        }
        off += self.d_reg;

        u[off..off + 16].copy_from_slice(lc_16);

        let mut h1 = [0.0f32; 32];
        linear_row_f32(
            &u[..u_total],
            &self.fc1_w,
            Some(&self.fc1_b),
            u_total,
            self.d_fc1,
            &mut h1[..self.d_fc1],
        );
        for v in &mut h1[..self.d_fc1] {
            *v = gelu_f32(*v);
        }

        let mut h2 = [0.0f32; 32];
        linear_row_f32(
            &h1[..self.d_fc1],
            &self.fc2_w,
            Some(&self.fc2_b),
            self.d_fc1,
            self.d_fc2,
            &mut h2[..self.d_fc2],
        );
        for v in &mut h2[..self.d_fc2] {
            *v = gelu_f32(*v);
        }

        let mut ah_out = [0.0f32; NUM_ACTIONS];
        let mut sk_out = [0.0f32; NUM_ACTIONS];
        linear_row_f32(
            &h2[..self.d_fc2],
            &self.ah_w,
            Some(&self.ah_b),
            self.d_fc2,
            NUM_ACTIONS,
            &mut ah_out,
        );
        linear_row_f32(lc_16, &self.skip_w, Some(&self.skip_b), 16, NUM_ACTIONS, &mut sk_out);

        let stacks = lc_16[6] * 5.0;
        let fee_bp = lc_16[7] * 2.0;
        let init_m = self.clip_margin * stacks;
        let q_anchor = lc_16[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4);

        let mut q_out = [0.0f32; NUM_ACTIONS];
        for a in 0..NUM_ACTIONS {
            let raw_adv = ah_out[a] + sk_out[a] + self.action_prior[a];
            let adv_roe = raw_adv * self.non_close_mask[a];
            q_out[a] = q_anchor + init_m * adv_roe;
        }
        q_out
    }
}

// ---------------------------------------------------------------------------
// 5. RidgeMesoMicroEntryScorer (`alpha=120`, `tau_v=+0.08`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RidgeScorer {
    pub h2_mean: [f32; H2_PENULT_DIM],
    pub h2_vt8_t: Vec<f32>, // (64, 8)
    pub feat_mean: [f32; 19],
    pub feat_std: [f32; 19],
    pub weights: [f32; 19],
    pub bias: f64,
    pub l2_alpha: f64,
    pub tau_v_usdt: f64,
}

impl RidgeScorer {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let (_, _, h2_vt8_t) = load_weight_transposed(z, "ridge__h2_vt8")?;
        Ok(Self {
            h2_mean: copy_fixed(z, "ridge__h2_mean")?,
            h2_vt8_t,
            feat_mean: copy_fixed(z, "ridge__feat_mean")?,
            feat_std: copy_fixed(z, "ridge__feat_std")?,
            weights: copy_fixed(z, "ridge__weights")?,
            bias: z.get_scalar_f64("ridge__bias")?,
            l2_alpha: z.get_scalar_f64("ridge__l2_alpha")?,
            tau_v_usdt: z.get_scalar_f64("ridge__tau_v_usdt")?,
        })
    }

    pub fn predict_one(
        &self,
        h2_0: &[f32; H2_PENULT_DIM],
        side_0: i32,
        probs_0: &[f32; 3],
        fee_bp: f64,
        spread_bp: f64,
        meso8_0: &[f32; MESO_SUMMARY_8_DIM],
    ) -> f64 {
        let sd = if side_0 >= 0 { 1.0f32 } else { -1.0f32 };
        let mut h2_diff = [0.0f32; H2_PENULT_DIM];
        for i in 0..H2_PENULT_DIM {
            h2_diff[i] = h2_0[i] - self.h2_mean[i];
        }
        let mut h2_pc8 = [0.0f32; 8];
        linear_row_f32(&h2_diff, &self.h2_vt8_t, None, 64, 8, &mut h2_pc8);
        for v in h2_pc8.iter_mut() {
            *v *= sd;
        }

        let rt_fee_n = ((2.0 * fee_bp) / 4.0) as f32;
        let sp_n = (spread_bp.clamp(0.0, 10.0) / 5.0) as f32;
        let m_edge = ((f64::from(probs_0[1]) - f64::from(probs_0[2])) as f32) * sd;

        let mut x_raw = [0.0f32; 19];
        x_raw[0..8].copy_from_slice(meso8_0);
        x_raw[8] = rt_fee_n;
        x_raw[9] = sp_n;
        x_raw[10] = m_edge;
        x_raw[11..19].copy_from_slice(&h2_pc8);

        let mut dot = 0.0f32;
        for (i, &xr) in x_raw.iter().enumerate() {
            let xn = (xr - self.feat_mean[i]) / self.feat_std[i];
            dot += xn * self.weights[i];
        }
        f64::from(dot) + self.bias
    }
}

// ---------------------------------------------------------------------------
// Frozen Configs & ShadowBundle Loader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MesoEntryGateConfig {
    pub edge_mode: String,
    pub tau_align: f64,
    pub tau_liq: f64,
    pub tau_tox: f64,
    pub sl_cap_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighRRTrailingConfig {
    pub edge_mode: String,
    pub z_min: f64,
    pub tau_liq: f64,
    pub tau_tox: f64,
    pub ridge_tau: Option<f64>,
    pub scale_mode: String,
    pub sl_param: f64,
    pub act_param: f64,
    pub trail_param: f64,
    pub be_floor_bp: f64,
    pub stall_sec: i64,
    pub stall_loss_bp: f64,
    pub stall_mfe_cap_bp: f64,
    pub meso_flip_th: Option<f64>,
    pub max_hold_sec: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniverseSymbolMeta {
    pub symbol: String,
    pub group: String,
    pub bitget_taker_fee_bps_per_side: f64,
    pub bitget_taker_fee_bps_roundtrip: f64,
    pub binance_symbol: String,
    pub bitget_symbol: String,
}

#[derive(Debug, Clone)]
pub struct ShadowBundle {
    pub models_npz_path: PathBuf,
    pub models_npz_sha256: String,
    pub meso_model: MesoFMV2Step4,
    pub micro_model: MicroFMSnipedV4R2,
    pub meso_q_socket_v1: MesoQSocketV1,
    pub micro_q_socket_v2: LifecycleQSocketV2,
    pub ridge_scorer: RidgeScorer,
    pub high_rr_cfg: HighRRTrailingConfig,
    pub arm2_gate_cfg: MesoEntryGateConfig,
    pub arm0_gate_cfg: MesoEntryGateConfig,
    pub universe_meta_72: HashMap<String, UniverseSymbolMeta>,
}

pub fn parse_universe_symbol_entry(sym: &str, v: &Value) -> UniverseSymbolMeta {
    let grp = v
        .get("group")
        .and_then(Value::as_str)
        .unwrap_or_else(|| crate::universe::resolve_fee_group_and_bp(sym).0)
        .to_string();
    let (_, default_side_bp) = crate::universe::resolve_fee_group_and_bp(sym);
    let side_bp = v
        .get("bitget_taker_fee_bps_per_side")
        .and_then(Value::as_f64)
        .unwrap_or(default_side_bp);
    let rt_bp = v
        .get("bitget_taker_fee_bps_roundtrip")
        .and_then(Value::as_f64)
        .unwrap_or(2.0 * side_bp);
    let default_pair = format!("{sym}USDT");
    // Binance USD-M Futures lists PEPE strictly as 1000-multiplier `1000PEPEUSDT`
    // (matching `meso_1m_seed_omd72_10800.npz` ~0.0039 price scale), whereas all
    // other 71 OMD-72 symbols default to `{sym}USDT`.
    let default_bn_pair = if sym == "PEPE" {
        "1000PEPEUSDT".to_string()
    } else {
        default_pair.clone()
    };
    let bn_sym = v
        .pointer("/binance/symbol")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&default_bn_pair)
        .to_string();
    let bg_sym = v
        .pointer("/bitget/symbol")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&default_pair)
        .to_string();
    UniverseSymbolMeta {
        symbol: sym.to_string(),
        group: grp,
        bitget_taker_fee_bps_per_side: side_bp,
        bitget_taker_fee_bps_roundtrip: rt_bp,
        binance_symbol: bn_sym,
        bitget_symbol: bg_sym,
    }
}

pub fn parse_universe_omd72_json(raw72: &Value) -> HashMap<String, UniverseSymbolMeta> {
    let mut out = HashMap::new();
    let has_symbols_key = raw72.get("symbols").is_some();
    let entries = raw72.get("symbols").unwrap_or(raw72);
    if let Some(obj) = entries.as_object() {
        for (sym, meta) in obj {
            let norm = sym.trim();
            if norm.is_empty() {
                continue;
            }
            if !has_symbols_key
                && (!meta.is_object() || !crate::universe::is_supported_base(norm))
            {
                continue;
            }
            if !meta.is_object() && !meta.is_null() {
                continue;
            }
            let canonical = norm.to_ascii_uppercase();
            out.insert(
                canonical.clone(),
                parse_universe_symbol_entry(&canonical, meta),
            );
        }
    } else if let Some(arr) = entries.as_array() {
        for meta in arr {
            if let Some(sym) = meta.get("symbol").and_then(Value::as_str).map(str::trim) {
                if !sym.is_empty() {
                    let canonical = sym.to_ascii_uppercase();
                    out.insert(
                        canonical.clone(),
                        parse_universe_symbol_entry(&canonical, meta),
                    );
                }
            }
        }
    }
    out
}

pub fn load_shadow_bundle(
    models_npz_path: &Path,
    manifest_path: Option<&Path>,
    universe_omd72_path: Option<&Path>,
) -> Result<ShadowBundle, String> {
    if !models_npz_path.exists() {
        return Err(format!(
            "Missing exported frozen models bundle: {}",
            models_npz_path.display()
        ));
    }
    let z = NpzArchive::load(models_npz_path)
        .map_err(|err| format!("Failed to load {}: {err}", models_npz_path.display()))?;
    let npz_sha = z.sha256_hex().to_string();

    if let Some(mp) = manifest_path.filter(|p| p.exists()) {
        let text = fs::read_to_string(mp)
            .map_err(|err| format!("Failed to read manifest {}: {err}", mp.display()))?;
        let manifest: Value = serde_json::from_str(&text)
            .map_err(|err| format!("Invalid manifest JSON {}: {err}", mp.display()))?;
        if let Some(exp_sha) = manifest
            .pointer("/exported_artifacts/shadow_v2_models_frozen.npz/sha256")
            .and_then(Value::as_str)
        {
            if npz_sha != exp_sha {
                return Err(format!("Bundle SHA256 mismatch: {npz_sha} != {exp_sha}"));
            }
        }
    }

    let meso_model = MesoFMV2Step4::from_npz(&z).map_err(|e| format!("MesoFM load error: {e}"))?;
    let micro_model =
        MicroFMSnipedV4R2::from_npz(&z).map_err(|e| format!("MicroFM load error: {e}"))?;
    let meso_q_socket_v1 =
        MesoQSocketV1::from_npz(&z).map_err(|e| format!("MesoQSocketV1 load error: {e}"))?;
    let micro_q_socket_v2 = LifecycleQSocketV2::from_npz(&z)
        .map_err(|e| format!("LifecycleQSocketV2 load error: {e}"))?;
    let ridge_scorer =
        RidgeScorer::from_npz(&z).map_err(|e| format!("RidgeScorer load error: {e}"))?;

    let spec: Value = serde_json::from_str(
        z.get_str("meta__strategy_spec_json")
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Invalid meta__strategy_spec_json: {e}"))?;

    let high_rr_cfg: HighRRTrailingConfig =
        serde_json::from_value(spec["arm5_high_rr_config"].clone())
            .map_err(|e| format!("Invalid arm5_high_rr_config: {e}"))?;

    let parse_gate = |key: &str| -> Result<MesoEntryGateConfig, String> {
        let raw = &spec[key];
        Ok(MesoEntryGateConfig {
            edge_mode: raw["edge_mode"]
                .as_str()
                .unwrap_or("60m_180m_blend")
                .to_string(),
            tau_align: raw["tau_align"].as_f64().unwrap_or(0.0),
            tau_liq: raw["tau_liq"].as_f64().unwrap_or(0.20),
            tau_tox: raw["tau_tox"].as_f64().unwrap_or(0.35),
            sl_cap_mode: raw["sl_cap_mode"]
                .as_str()
                .unwrap_or("arena_100x_only")
                .to_string(),
        })
    };
    let arm2_gate_cfg = parse_gate("arm2_hard_mode2_gate_config")?;
    let arm0_gate_cfg = parse_gate("arm0_mode1_gate_config")?;

    let univ_10: Value = serde_json::from_str(
        z.get_str("meta__universe_10_json")
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Invalid meta__universe_10_json: {e}"))?;

    let inferred_u72 = match universe_omd72_path {
        Some(u_path) => {
            if !u_path.exists() {
                return Err(format!(
                    "Missing explicit universe_omd72 json: {}",
                    u_path.display()
                ));
            }
            Some(u_path.to_path_buf())
        }
        None => models_npz_path.parent().and_then(|p| {
            ["meso_universe_omd72.json", "universe_omd72.json"]
                .into_iter()
                .map(|name| p.join(name))
                .find(|cand| cand.is_file())
        }),
    };

    let mut universe_meta_72 = if let Some(u72_path) = inferred_u72 {
        let text = fs::read_to_string(&u72_path)
            .map_err(|e| format!("Failed to read {}: {e}", u72_path.display()))?;
        let raw72: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid JSON in {}: {e}", u72_path.display()))?;
        parse_universe_omd72_json(&raw72)
    } else {
        parse_universe_omd72_json(&univ_10)
    };

    // Ensure all 72 OMD-72 symbols have valid metadata entries even if only 10 were embedded.
    for &sym in &crate::universe::SNIPED_72 {
        universe_meta_72
            .entry(sym.to_string())
            .or_insert_with(|| parse_universe_symbol_entry(sym, &Value::Null));
    }

    Ok(ShadowBundle {
        models_npz_path: models_npz_path.to_path_buf(),
        models_npz_sha256: npz_sha,
        meso_model,
        micro_model,
        meso_q_socket_v1,
        micro_q_socket_v2,
        ridge_scorer,
        high_rr_cfg,
        arm2_gate_cfg,
        arm0_gate_cfg,
        universe_meta_72,
    })
}
