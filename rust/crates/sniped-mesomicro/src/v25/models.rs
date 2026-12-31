//! Pure-`f32` forward inference engines for Route B Stage 4:
//!   1. `MesoFMV25` (`mesofm_v2_5_frozen.npz`, 211,188 params, 6 tokens, 4 heads incl. calibrated `p_whipsaw`)
//!   2. `MesoV25EntryFiLMSocket` (`coupling_v2_5_frozen.npz`, 7,487 params)
//!   3. `MesoV25LifecycleQSocket` (`coupling_v2_5_frozen.npz`, 9,230 params, CLOSE-anchored, frozen prior)
//!
//! All linear layers, activations, and biased-variance LayerNorm (`eps = 1e-5_f32`) run strictly
//! in `f32` matching `PureNumpyMesoFMV25` and `PureNumpyCouplingV25Bundle` within `<= 1e-6`.

use serde_json::Value;

use crate::npz::{transpose_2d_f32, NpzArchive, NpzError};

use super::features::{
    augment_xsec10, build_entry_film_cond_24, build_micro_prob_features_3,
    sanitize_lc16_zero_group_id_v25,
};
use super::{
    Side, V25Error, ENTRY_COND_SCALAR_DIM_V25, H2_DIM_V25, LC_CLEAN_DIM_V25, MESO_ENV_DIM_V25,
    MICRO_PROB_FEAT_DIM_V25, NUM_ACTIONS_V25, N_CTX_FEAT_V25, N_REGIME_BASE_V25, N_REGIME_FEAT_V25,
    N_TF_FEAT_V25, N_XSEC_AUG_V25, N_XSEC_FEAT_V25, Z_MESO_DIM_V25, Z_REGIME_DIM_V25,
};

// ---------------------------------------------------------------------------
// Pure `f32` Forward Primitives
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn silu_f32_v25(x: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + (-x.clamp(-80.0f32, 80.0f32)).exp());
    x * sig
}

#[inline]
pub(crate) fn sigmoid_f32_v25(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x.clamp(-80.0f32, 80.0f32)).exp())
}

#[inline]
pub(crate) fn softplus_f32_v25(x: f32) -> f32 {
    if x > 20.0f32 {
        x
    } else {
        x.clamp(-80.0f32, 20.0f32).exp().ln_1p()
    }
}

#[inline]
pub(crate) fn softmax_f32_v25(x: &[f32], out: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in x {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        let e = (v - mx).exp();
        *dst = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for dst in out.iter_mut() {
        *dst *= inv;
    }
}

/// Pure-`f32` LayerNorm with biased variance (`1/N`) and `eps = 1e-5_f32`, matching
/// `np_layernorm` (`diff / sqrt(var + eps)`) with 4-lane pairwise `f32` summation.
#[inline]
pub(crate) fn layernorm_f32_v25(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0f32 / (n as f32);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += x[i];
        s1 += x[i + 1];
        s2 += x[i + 2];
        s3 += x[i + 3];
        i += 4;
    }
    let mut st = 0.0f32;
    while i < n {
        st += x[i];
        i += 1;
    }
    let mu = (((s0 + s1) + (s2 + s3)) + st) * inv_n;

    let (mut v0, mut v1, mut v2, mut v3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0usize;
    while i + 4 <= n {
        let d0 = x[i] - mu;
        let d1 = x[i + 1] - mu;
        let d2 = x[i + 2] - mu;
        let d3 = x[i + 3] - mu;
        v0 += d0 * d0;
        v1 += d1 * d1;
        v2 += d2 * d2;
        v3 += d3 * d3;
        i += 4;
    }
    let mut vt = 0.0f32;
    while i < n {
        let d = x[i] - mu;
        vt += d * d;
        i += 1;
    }
    let var = (((v0 + v1) + (v2 + v3)) + vt) * inv_n;
    let std = (var + 1e-5f32).sqrt();
    for j in 0..n {
        out[j] = ((x[j] - mu) / std) * weight[j] + bias[j];
    }
}

/// Pure-`f32` row-vector x transposed weight matrix: `out[0..n] = x[0..k] @ w_t[k, n] (+ bias)`.
/// Uses 8-lane pairwise `f32::mul_add` FMA (zero `f64`, zero heap allocation) matching OpenBLAS
/// AVX2 `sgemv` single-rounding FMA precision.
#[inline]
pub(crate) fn linear_f32_v25(
    x: &[f32],
    w_t: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    for (j, dst) in out[..n].iter_mut().enumerate() {
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut i = 0usize;
        while i + 8 <= k {
            a0 = x[i].mul_add(w_t[i * n + j], a0);
            a1 = x[i + 1].mul_add(w_t[(i + 1) * n + j], a1);
            a2 = x[i + 2].mul_add(w_t[(i + 2) * n + j], a2);
            a3 = x[i + 3].mul_add(w_t[(i + 3) * n + j], a3);
            a4 = x[i + 4].mul_add(w_t[(i + 4) * n + j], a4);
            a5 = x[i + 5].mul_add(w_t[(i + 5) * n + j], a5);
            a6 = x[i + 6].mul_add(w_t[(i + 6) * n + j], a6);
            a7 = x[i + 7].mul_add(w_t[(i + 7) * n + j], a7);
            i += 8;
        }
        let mut tail = 0.0f32;
        while i < k {
            tail = x[i].mul_add(w_t[i * n + j], tail);
            i += 1;
        }
        let s = (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) + tail;
        *dst = match bias {
            Some(b) => s + b[j],
            None => s,
        };
    }
}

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

// ---------------------------------------------------------------------------
// 1. CausalTCNV25 & MesoFMV25 (`mesofm_v2_5_frozen.npz`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct EventAttentionPoolV25 {
    qkv_wt: Vec<f32>,
    pos_k: Vec<f32>,
    out_wt: Vec<f32>,
    out_b: Vec<f32>,
    gate: f32,
}

#[derive(Debug, Clone)]
pub struct CausalTCNV25 {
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
    pool: Option<EventAttentionPoolV25>,
    skip_wt: Vec<f32>,
    skip_b: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
}

impl CausalTCNV25 {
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
            Some(EventAttentionPoolV25 {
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

    pub fn forward_one(&self, x: &[f32], out: &mut [f32]) {
        let l = self.seq_len;
        let d = self.d_model;
        let c_in = N_TF_FEAT_V25;

        let mut b_buf = vec![0.0f32; (l + 1) * d];
        for t in 0..l {
            let x_row = &x[t * c_in..(t + 1) * c_in];
            let h_row = &mut b_buf[(t + 1) * d..(t + 2) * d];
            linear_f32_v25(x_row, &self.proj_wt, Some(&self.proj_b), c_in, d, h_row);
            for v in h_row.iter_mut() {
                *v = silu_f32_v25(*v);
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
                linear_f32_v25(&cat3, w_t, Some(bias), 3 * d, d, &mut conv_out);
                let cur_h = &b_buf[(t + 1) * d..(t + 2) * d];
                let dst_h = &mut next_h[t * d..(t + 1) * d];
                for j in 0..d {
                    dst_h[j] = cur_h[j] + silu_f32_v25(conv_out[j]);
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
                linear_f32_v25(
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
                    dot = q[j].mul_add(k_base[j] + pk[j], dot);
                }
                scores[t] = dot * self.attn_scale;
            }
            let mut attn = vec![0.0f32; l];
            softmax_f32_v25(&scores, &mut attn);
            let mut ctx_v = vec![0.0f32; da];
            for t in 0..l {
                let w = attn[t];
                let v_row = &qkv[t * 3 * da + 2 * da..(t + 1) * 3 * da];
                for j in 0..da {
                    ctx_v[j] = w.mul_add(v_row[j], ctx_v[j]);
                }
            }
            let mut ctx_proj = vec![0.0f32; d];
            linear_f32_v25(&ctx_v, &pool.out_wt, Some(&pool.out_b), da, d, &mut ctx_proj);
            for j in 0..d {
                pooled[j] += pool.gate * ctx_proj[j];
            }
        }

        let x_last = &x[(l - 1) * c_in..l * c_in];
        let mut skip_out = vec![0.0f32; d];
        linear_f32_v25(x_last, &self.skip_wt, Some(&self.skip_b), c_in, d, &mut skip_out);
        for j in 0..d {
            pooled[j] += skip_out[j];
        }
        layernorm_f32_v25(&pooled, &self.norm_w, &self.norm_b, out);
    }
}

#[derive(Debug, Clone)]
pub struct MesoFMV25Output {
    pub z_regime: [f32; Z_REGIME_DIM_V25],
    pub z_meso: [f32; Z_MESO_DIM_V25],
    pub mu_ret_bps: [f32; 4],
    pub sigma_ret_bps: [f32; 4],
    pub z_edge_h: [f32; 4],
    pub log1p_up_q50: [f32; 4],
    pub log1p_up_q80: [f32; 4],
    pub log1p_dn_q50: [f32; 4],
    pub log1p_dn_q80: [f32; 4],
    pub up_q50_bps: [f32; 4],
    pub up_q80_bps: [f32; 4],
    pub dn_q50_bps: [f32; 4],
    pub dn_q80_bps: [f32; 4],
    pub pred_mfe_q50_bps: [f32; 4],
    pub pred_mae_q80_bps: [f32; 4],
    pub raw_liq_logits: [[f32; 4]; 4],
    pub pred_liq_logits: [[f32; 4]; 4],
    pub pred_toxic_logits: [f32; 2],
    pub raw_whipsaw_logit: f32,
    pub pred_whipsaw_logit: f32,
    pub p_whipsaw: f32,
    pub p_liq50_1h: [f32; 2],
    pub p_liq100_1h: [f32; 2],
    pub p_tox: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct MesoFMV25 {
    pub d: usize,
    pub nh: usize,
    pub hd: usize,
    pub n_tokens: usize,
    attn_scale: f32,
    pub input_clip: f32,
    sigma_min_bps: f32,
    sigma_max_bps: f32,
    log1p_exc_max: f32,
    liq_log_temp_min: f32,
    liq_log_temp_max: f32,
    liq_bias_clip: f32,
    whip_log_temp_min: f32,
    whip_log_temp_max: f32,
    whip_bias_clip: f32,

    seq_med: [f32; N_TF_FEAT_V25],
    seq_iqr: [f32; N_TF_FEAT_V25],
    ctx_med: [f32; N_CTX_FEAT_V25],
    ctx_iqr: [f32; N_CTX_FEAT_V25],
    reg_med: [f32; N_REGIME_FEAT_V25],
    reg_iqr: [f32; N_REGIME_FEAT_V25],
    xsec_med: [f32; N_XSEC_FEAT_V25],
    xsec_iqr: [f32; N_XSEC_FEAT_V25],
    h_sqrt_scale: [f32; 4],

    pub enc_1m: CausalTCNV25,
    pub enc_3m: CausalTCNV25,
    pub enc_5m: CausalTCNV25,
    pub enc_15m: CausalTCNV25,

    ctx_lin_wt: Vec<f32>,
    ctx_lin_b: Vec<f32>,
    ctx_norm_w: Vec<f32>,
    ctx_norm_b: Vec<f32>,

    xsec_lin_wt: Vec<f32>,
    xsec_lin_b: Vec<f32>,
    xsec_norm_w: Vec<f32>,
    xsec_norm_b: Vec<f32>,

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

    whip_temp_wt: Vec<f32>,
    whip_temp_b: Vec<f32>,
    whip_bias_wt: Vec<f32>,
    whip_bias_b: Vec<f32>,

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

    whip_fc1_wt: Vec<f32>,
    whip_fc1_b: Vec<f32>,
    whip_norm1_w: Vec<f32>,
    whip_norm1_b: Vec<f32>,
    whip_fc2_wt: Vec<f32>,
    whip_fc2_b: Vec<f32>,
}

impl MesoFMV25 {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let cfg: Value = serde_json::from_str(z.get_str("meso25__model_config_json")?).map_err(
            |err| NpzError::Npy {
                name: "meso25__model_config_json".to_string(),
                reason: err.to_string(),
            },
        )?;
        let d = cfg["d_scale"].as_u64().unwrap_or(44) as usize;
        let nh = cfg["attn_heads"].as_u64().unwrap_or(4) as usize;
        let hd = d / nh;
        let ea_dim = cfg["event_attn_dim"].as_u64().unwrap_or(9) as usize;
        let input_clip = cfg["input_clip"].as_f64().unwrap_or(6.0) as f32;
        let sigma_min_bps = cfg["sigma_min_bps"].as_f64().unwrap_or(2.5) as f32;
        let sigma_max_bps = cfg["sigma_max_bps"].as_f64().unwrap_or(400.0) as f32;
        let log1p_exc_max = cfg["log1p_exc_max"].as_f64().unwrap_or(6.5) as f32;

        let liq_log_temp_min = cfg["liq_temp_min"].as_f64().unwrap_or(0.5).ln() as f32;
        let liq_log_temp_max = cfg["liq_temp_max"].as_f64().unwrap_or(3.0).ln() as f32;
        let liq_bias_clip = cfg["liq_bias_clip"].as_f64().unwrap_or(1.0) as f32;

        let whip_log_temp_min = cfg["whip_temp_min"].as_f64().unwrap_or(0.5).ln() as f32;
        let whip_log_temp_max = cfg["whip_temp_max"].as_f64().unwrap_or(3.0).ln() as f32;
        let whip_bias_clip = cfg["whip_bias_clip"].as_f64().unwrap_or(1.5) as f32;

        Ok(Self {
            d,
            nh,
            hd,
            n_tokens: 6,
            attn_scale: (hd as f64).powf(-0.5) as f32,
            input_clip,
            sigma_min_bps,
            sigma_max_bps,
            log1p_exc_max,
            liq_log_temp_min,
            liq_log_temp_max,
            liq_bias_clip,
            whip_log_temp_min,
            whip_log_temp_max,
            whip_bias_clip,
            seq_med: copy_fixed(z, "meso25__seq_med")?,
            seq_iqr: copy_fixed(z, "meso25__seq_iqr")?,
            ctx_med: copy_fixed(z, "meso25__ctx_med")?,
            ctx_iqr: copy_fixed(z, "meso25__ctx_iqr")?,
            reg_med: copy_fixed(z, "meso25__reg_med")?,
            reg_iqr: copy_fixed(z, "meso25__reg_iqr")?,
            xsec_med: copy_fixed(z, "meso25__xsec_med")?,
            xsec_iqr: copy_fixed(z, "meso25__xsec_iqr")?,
            h_sqrt_scale: copy_fixed(z, "meso25__h_sqrt_scale")?,
            enc_1m: CausalTCNV25::from_npz(
                z,
                "meso25__enc_1m",
                cfg["seq_len_1m"].as_u64().unwrap_or(15) as usize,
                d,
                ea_dim,
            )?,
            enc_3m: CausalTCNV25::from_npz(
                z,
                "meso25__enc_3m",
                cfg["seq_len_3m"].as_u64().unwrap_or(10) as usize,
                d,
                ea_dim,
            )?,
            enc_5m: CausalTCNV25::from_npz(
                z,
                "meso25__enc_5m",
                cfg["seq_len_5m"].as_u64().unwrap_or(12) as usize,
                d,
                ea_dim,
            )?,
            enc_15m: CausalTCNV25::from_npz(
                z,
                "meso25__enc_15m",
                cfg["seq_len_15m"].as_u64().unwrap_or(24) as usize,
                d,
                ea_dim,
            )?,
            ctx_lin_wt: load_weight_transposed(z, "meso25__ctx_lin.weight")?.2,
            ctx_lin_b: load_vec_f32(z, "meso25__ctx_lin.bias")?,
            ctx_norm_w: load_vec_f32(z, "meso25__ctx_norm.weight")?,
            ctx_norm_b: load_vec_f32(z, "meso25__ctx_norm.bias")?,
            xsec_lin_wt: load_weight_transposed(z, "meso25__xsec_lin.weight")?.2,
            xsec_lin_b: load_vec_f32(z, "meso25__xsec_lin.bias")?,
            xsec_norm_w: load_vec_f32(z, "meso25__xsec_norm.weight")?,
            xsec_norm_b: load_vec_f32(z, "meso25__xsec_norm.bias")?,
            reg_fc1_wt: load_weight_transposed(z, "meso25__regime_encoder.fc1.weight")?.2,
            reg_fc1_b: load_vec_f32(z, "meso25__regime_encoder.fc1.bias")?,
            reg_norm_w: load_vec_f32(z, "meso25__regime_encoder.norm.weight")?,
            reg_norm_b: load_vec_f32(z, "meso25__regime_encoder.norm.bias")?,
            reg_fc2_wt: load_weight_transposed(z, "meso25__regime_encoder.fc2.weight")?.2,
            reg_fc2_b: load_vec_f32(z, "meso25__regime_encoder.fc2.bias")?,
            reg_out_norm_w: load_vec_f32(z, "meso25__regime_encoder.out_norm.weight")?,
            reg_out_norm_b: load_vec_f32(z, "meso25__regime_encoder.out_norm.bias")?,
            reg_z_scale: load_vec_f32(z, "meso25__regime_encoder.z_scale")?[0],
            liq_temp_wt: load_weight_transposed(z, "meso25__liq_calibrator.temp_head.weight")?.2,
            liq_temp_b: load_vec_f32(z, "meso25__liq_calibrator.temp_head.bias")?,
            liq_bias_wt: load_weight_transposed(z, "meso25__liq_calibrator.bias_head.weight")?.2,
            liq_bias_b: load_vec_f32(z, "meso25__liq_calibrator.bias_head.bias")?,
            whip_temp_wt: load_weight_transposed(z, "meso25__whipsaw_calibrator.temp_head.weight")?
                .2,
            whip_temp_b: load_vec_f32(z, "meso25__whipsaw_calibrator.temp_head.bias")?,
            whip_bias_wt: load_weight_transposed(z, "meso25__whipsaw_calibrator.bias_head.weight")?
                .2,
            whip_bias_b: load_vec_f32(z, "meso25__whipsaw_calibrator.bias_head.bias")?,
            attn_qkv_wt: load_weight_transposed(z, "meso25__attn_qkv.weight")?.2,
            attn_qkv_b: load_vec_f32(z, "meso25__attn_qkv.bias")?,
            attn_out_wt: load_weight_transposed(z, "meso25__attn_out.weight")?.2,
            attn_out_b: load_vec_f32(z, "meso25__attn_out.bias")?,
            attn_norm_w: load_vec_f32(z, "meso25__attn_norm.weight")?,
            attn_norm_b: load_vec_f32(z, "meso25__attn_norm.bias")?,
            film1_wt: load_weight_transposed(z, "meso25__film1.weight")?.2,
            film1_b: load_vec_f32(z, "meso25__film1.bias")?,
            film2_wt: load_weight_transposed(z, "meso25__film2.weight")?.2,
            film2_b: load_vec_f32(z, "meso25__film2.bias")?,
            tr1_wt: load_weight_transposed(z, "meso25__tr1.weight")?.2,
            tr1_b: load_vec_f32(z, "meso25__tr1.bias")?,
            tr_norm1_w: load_vec_f32(z, "meso25__tr_norm1.weight")?,
            tr_norm1_b: load_vec_f32(z, "meso25__tr_norm1.bias")?,
            tr2_wt: load_weight_transposed(z, "meso25__tr2.weight")?.2,
            tr2_b: load_vec_f32(z, "meso25__tr2.bias")?,
            tr_norm2_w: load_vec_f32(z, "meso25__tr_norm2.weight")?,
            tr_norm2_b: load_vec_f32(z, "meso25__tr_norm2.bias")?,
            head_film_wt: load_weight_transposed(z, "meso25__head_film.weight")?.2,
            head_film_b: load_vec_f32(z, "meso25__head_film.bias")?,
            ret_fc1_wt: load_weight_transposed(z, "meso25__ret_fc1.weight")?.2,
            ret_fc1_b: load_vec_f32(z, "meso25__ret_fc1.bias")?,
            ret_fc2_wt: load_weight_transposed(z, "meso25__ret_fc2.weight")?.2,
            ret_fc2_b: load_vec_f32(z, "meso25__ret_fc2.bias")?,
            risk_fc1_wt: load_weight_transposed(z, "meso25__risk_fc1.weight")?.2,
            risk_fc1_b: load_vec_f32(z, "meso25__risk_fc1.bias")?,
            risk_fc2_wt: load_weight_transposed(z, "meso25__risk_fc2.weight")?.2,
            risk_fc2_b: load_vec_f32(z, "meso25__risk_fc2.bias")?,
            tox_fc1_wt: load_weight_transposed(z, "meso25__tox_fc1.weight")?.2,
            tox_fc1_b: load_vec_f32(z, "meso25__tox_fc1.bias")?,
            tox_fc2_wt: load_weight_transposed(z, "meso25__tox_fc2.weight")?.2,
            tox_fc2_b: load_vec_f32(z, "meso25__tox_fc2.bias")?,
            whip_fc1_wt: load_weight_transposed(z, "meso25__whip_fc1.weight")?.2,
            whip_fc1_b: load_vec_f32(z, "meso25__whip_fc1.bias")?,
            whip_norm1_w: load_vec_f32(z, "meso25__whip_norm1.weight")?,
            whip_norm1_b: load_vec_f32(z, "meso25__whip_norm1.bias")?,
            whip_fc2_wt: load_weight_transposed(z, "meso25__whip_fc2.weight")?.2,
            whip_fc2_b: load_vec_f32(z, "meso25__whip_fc2.bias")?,
        })
    }

    fn scale_seq(&self, src: &[f32], seq_len: usize) -> Vec<f32> {
        let c = self.input_clip;
        let mut dst = vec![0.0f32; seq_len * N_TF_FEAT_V25];
        for t in 0..seq_len {
            let s_row = &src[t * N_TF_FEAT_V25..(t + 1) * N_TF_FEAT_V25];
            let d_row = &mut dst[t * N_TF_FEAT_V25..(t + 1) * N_TF_FEAT_V25];
            for j in 0..N_TF_FEAT_V25 {
                d_row[j] = ((s_row[j] - self.seq_med[j]) / self.seq_iqr[j]).clamp(-c, c);
            }
        }
        dst
    }

    /// Single-sample forward pass matching `PureNumpyMesoFMV25.forward` (`mesofm_v2_5_numpy_ref.py:792-987`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_one(
        &self,
        x1: &[f32],
        x3: &[f32],
        x5: &[f32],
        x15: &[f32],
        xctx: &[f32; N_CTX_FEAT_V25],
        x_regime: &[f32; N_REGIME_FEAT_V25],
        x_xsec: &[f32; N_XSEC_FEAT_V25],
    ) -> MesoFMV25Output {
        let d = self.d; // 44
        let nt = self.n_tokens; // 6
        let l15 = self.enc_15m.seq_len; // 24
        let x15_last = &x15[(l15 - 1) * N_TF_FEAT_V25..l15 * N_TF_FEAT_V25];

        // Exact mirror of `mesofm_v2_5_numpy_ref.py:805` (`np.expm1(x15_c15.astype(np.float64)).astype(np.float32)`)
        let x15_c15 = (x15_last[15] + 3.0f32).clamp(0.1f32, 7.5f32);
        let atr15_bps = (f64::from(x15_c15).exp_m1() as f32).clamp(5.0f32, 200.0f32);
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

        let mut nc = [0.0f32; N_CTX_FEAT_V25];
        for j in 0..N_CTX_FEAT_V25 {
            nc[j] = ((xctx[j] - self.ctx_med[j]) / self.ctx_iqr[j]).clamp(-c, c);
        }
        let mut nreg = [0.0f32; N_REGIME_FEAT_V25];
        for j in 0..N_REGIME_FEAT_V25 {
            nreg[j] = ((x_regime[j] - self.reg_med[j]) / self.reg_iqr[j]).clamp(-c, c);
        }
        let mut nxsec = [0.0f32; N_XSEC_FEAT_V25];
        let mut xsec_clipped = [0.0f32; N_XSEC_FEAT_V25];
        for j in 0..N_XSEC_FEAT_V25 {
            nxsec[j] = ((x_xsec[j] - self.xsec_med[j]) / self.xsec_iqr[j]).clamp(-c, c);
            xsec_clipped[j] = x_xsec[j].clamp(-8.0f32, 8.0f32);
        }

        let rwa_gap8 = &nreg[N_REGIME_BASE_V25..N_REGIME_FEAT_V25]; // [8]
        let xsec_aug = augment_xsec10(&xsec_clipped, &nxsec); // [16]

        let mut tokens = vec![0.0f32; nt * d];
        self.enc_1m.forward_one(&n1, &mut tokens[0..d]);
        self.enc_3m.forward_one(&n3, &mut tokens[d..2 * d]);
        self.enc_5m.forward_one(&n5, &mut tokens[2 * d..3 * d]);
        self.enc_15m.forward_one(&n15, &mut tokens[3 * d..4 * d]);

        let mut ctx_h = vec![0.0f32; d];
        linear_f32_v25(
            &nc,
            &self.ctx_lin_wt,
            Some(&self.ctx_lin_b),
            N_CTX_FEAT_V25,
            d,
            &mut ctx_h,
        );
        for v in ctx_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        layernorm_f32_v25(
            &ctx_h,
            &self.ctx_norm_w,
            &self.ctx_norm_b,
            &mut tokens[4 * d..5 * d],
        );

        let mut xsec_h = vec![0.0f32; d];
        linear_f32_v25(
            &xsec_aug,
            &self.xsec_lin_wt,
            Some(&self.xsec_lin_b),
            N_XSEC_AUG_V25,
            d,
            &mut xsec_h,
        );
        for v in xsec_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        layernorm_f32_v25(
            &xsec_h,
            &self.xsec_norm_w,
            &self.xsec_norm_b,
            &mut tokens[5 * d..6 * d],
        );

        // 6-token multi-head self-attention (nh=4, hd=11)
        let mut qkv = vec![0.0f32; nt * 3 * d];
        for tok in 0..nt {
            linear_f32_v25(
                &tokens[tok * d..(tok + 1) * d],
                &self.attn_qkv_wt,
                Some(&self.attn_qkv_b),
                d,
                3 * d,
                &mut qkv[tok * 3 * d..(tok + 1) * 3 * d],
            );
        }
        let mut attn_concat = vec![0.0f32; nt * d];
        for h_idx in 0..self.nh {
            let hd = self.hd;
            for tq in 0..nt {
                let q_off = tq * 3 * d + h_idx * hd;
                let q_vec = &qkv[q_off..q_off + hd];
                let mut scores = [0.0f32; 6];
                for (tk, score_slot) in scores.iter_mut().enumerate().take(nt) {
                    let k_off = tk * 3 * d + d + h_idx * hd;
                    let k_vec = &qkv[k_off..k_off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot = q_vec[j].mul_add(k_vec[j], dot);
                    }
                    *score_slot = dot * self.attn_scale;
                }
                let mut aw = [0.0f32; 6];
                softmax_f32_v25(&scores[..nt], &mut aw[..nt]);
                let dst = &mut attn_concat[tq * d + h_idx * hd..tq * d + (h_idx + 1) * hd];
                dst.fill(0.0);
                for (tk, &w) in aw.iter().enumerate().take(nt) {
                    let v_off = tk * 3 * d + 2 * d + h_idx * hd;
                    let v_vec = &qkv[v_off..v_off + hd];
                    for j in 0..hd {
                        dst[j] = w.mul_add(v_vec[j], dst[j]);
                    }
                }
            }
        }

        let flat_dim = nt * d; // 264
        let mut flat = vec![0.0f32; flat_dim];
        let mut ao = vec![0.0f32; d];
        let mut res_tok = vec![0.0f32; d];
        for tok in 0..nt {
            linear_f32_v25(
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
            layernorm_f32_v25(
                &res_tok,
                &self.attn_norm_w,
                &self.attn_norm_b,
                &mut flat[tok * d..(tok + 1) * d],
            );
        }

        // RegimeEncoderV25 (28 -> 40 -> 16 * z_scale)
        let reg_hid = self.reg_fc1_b.len(); // 40
        let mut reg_h1 = vec![0.0f32; reg_hid];
        linear_f32_v25(
            &nreg,
            &self.reg_fc1_wt,
            Some(&self.reg_fc1_b),
            N_REGIME_FEAT_V25,
            reg_hid,
            &mut reg_h1,
        );
        for v in reg_h1.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut rh = vec![0.0f32; reg_hid];
        layernorm_f32_v25(&reg_h1, &self.reg_norm_w, &self.reg_norm_b, &mut rh);

        let mut reg_h2 = [0.0f32; Z_REGIME_DIM_V25];
        linear_f32_v25(
            &rh,
            &self.reg_fc2_wt,
            Some(&self.reg_fc2_b),
            reg_hid,
            Z_REGIME_DIM_V25,
            &mut reg_h2,
        );
        let mut z_regime = [0.0f32; Z_REGIME_DIM_V25];
        layernorm_f32_v25(
            &reg_h2,
            &self.reg_out_norm_w,
            &self.reg_out_norm_b,
            &mut z_regime,
        );
        for v in z_regime.iter_mut() {
            *v *= self.reg_z_scale;
        }

        // FiLM conditioning (48D: z_regime[16] + clock8[8] + rwa_gap8[8] + xsec_aug[16])
        let mut film_in = [0.0f32; 48];
        film_in[0..16].copy_from_slice(&z_regime);
        film_in[16..24].copy_from_slice(&xctx[24..32]);
        film_in[24..32].copy_from_slice(rwa_gap8);
        film_in[32..48].copy_from_slice(&xsec_aug);

        let film_hid = self.film1_b.len(); // 64
        let mut film_h = vec![0.0f32; film_hid];
        linear_f32_v25(
            &film_in,
            &self.film1_wt,
            Some(&self.film1_b),
            48,
            film_hid,
            &mut film_h,
        );
        for v in film_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut film_gb = vec![0.0f32; 2 * flat_dim];
        linear_f32_v25(
            &film_h,
            &self.film2_wt,
            Some(&self.film2_b),
            film_hid,
            2 * flat_dim,
            &mut film_gb,
        );
        let mut tr_in = vec![0.0f32; flat_dim + Z_REGIME_DIM_V25];
        for i in 0..flat_dim {
            tr_in[i] = flat[i] * (1.0f32 + film_gb[i].tanh()) + film_gb[flat_dim + i];
        }
        tr_in[flat_dim..flat_dim + Z_REGIME_DIM_V25].copy_from_slice(&z_regime);

        // Trunk (280 -> 128 -> 64)
        let tr_hid = self.tr1_b.len(); // 128
        let mut tr_pre1 = vec![0.0f32; tr_hid];
        linear_f32_v25(
            &tr_in,
            &self.tr1_wt,
            Some(&self.tr1_b),
            flat_dim + Z_REGIME_DIM_V25,
            tr_hid,
            &mut tr_pre1,
        );
        let mut tr_h = vec![0.0f32; tr_hid];
        layernorm_f32_v25(&tr_pre1, &self.tr_norm1_w, &self.tr_norm1_b, &mut tr_h);
        for v in tr_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut tr_pre2 = [0.0f32; Z_MESO_DIM_V25];
        linear_f32_v25(
            &tr_h,
            &self.tr2_wt,
            Some(&self.tr2_b),
            tr_hid,
            Z_MESO_DIM_V25,
            &mut tr_pre2,
        );
        let mut z_meso = [0.0f32; Z_MESO_DIM_V25];
        layernorm_f32_v25(&tr_pre2, &self.tr_norm2_w, &self.tr_norm2_b, &mut z_meso);

        // Head FiLM (40D: z_regime[16] + rwa_gap8[8] + xsec_aug[16] -> 128D)
        let mut head_cond = [0.0f32; 40];
        head_cond[0..16].copy_from_slice(&z_regime);
        head_cond[16..24].copy_from_slice(rwa_gap8);
        head_cond[24..40].copy_from_slice(&xsec_aug);

        let mut h_gb = [0.0f32; 2 * Z_MESO_DIM_V25];
        linear_f32_v25(
            &head_cond,
            &self.head_film_wt,
            Some(&self.head_film_b),
            40,
            2 * Z_MESO_DIM_V25,
            &mut h_gb,
        );
        let mut h = [0.0f32; Z_MESO_DIM_V25];
        for i in 0..Z_MESO_DIM_V25 {
            h[i] = silu_f32_v25(z_meso[i]) * (1.0f32 + h_gb[i].tanh()) + h_gb[Z_MESO_DIM_V25 + i];
        }

        // h_vol (91D: h[64] + log(atr15/25)[1] + clip(x15[-1,16],-0.8,3.0)[1] + xctx[31][1] + rwa_gap8[8] + xsec_aug[16])
        let mut h_vol = [0.0f32; 91];
        h_vol[0..64].copy_from_slice(&h);
        h_vol[64] = (atr15_bps / 25.0f32).ln();
        h_vol[65] = x15_last[16].clamp(-0.8f32, 3.0f32);
        h_vol[66] = xctx[31];
        h_vol[67..75].copy_from_slice(rwa_gap8);
        h_vol[75..91].copy_from_slice(&xsec_aug);

        // Head 1: Heteroscedastic Student-t across [5m, 15m, 30m, 60m]
        let ret_hid = self.ret_fc1_b.len(); // 64
        let mut ret_h = vec![0.0f32; ret_hid];
        linear_f32_v25(
            &h_vol,
            &self.ret_fc1_wt,
            Some(&self.ret_fc1_b),
            91,
            ret_hid,
            &mut ret_h,
        );
        for v in ret_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut ret_raw = [0.0f32; 8];
        linear_f32_v25(
            &ret_h,
            &self.ret_fc2_wt,
            Some(&self.ret_fc2_b),
            ret_hid,
            8,
            &mut ret_raw,
        );

        let mut mu_ret_bps = [0.0f32; 4];
        let mut sigma_ret_bps = [0.0f32; 4];
        let mut z_edge_h = [0.0f32; 4];
        for j in 0..4 {
            mu_ret_bps[j] = ret_raw[j];
            let raw_log_sigma = ret_raw[4 + j] * 2.0f32 + 0.55f32 * atr_scale[j];
            let sig = (softplus_f32_v25(raw_log_sigma) + self.sigma_min_bps)
                .clamp(self.sigma_min_bps, self.sigma_max_bps);
            sigma_ret_bps[j] = sig;
            z_edge_h[j] = mu_ret_bps[j] / sig.max(1e-6f32);
        }

        // Head 2: Non-crossing Pinball Quantile Envelopes + Calibrated Liquidation Hazard
        let risk_hid = self.risk_fc1_b.len(); // 64
        let mut risk_h = vec![0.0f32; risk_hid];
        linear_f32_v25(
            &h_vol,
            &self.risk_fc1_wt,
            Some(&self.risk_fc1_b),
            91,
            risk_hid,
            &mut risk_h,
        );
        for v in risk_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut rr = [0.0f32; 32];
        linear_f32_v25(
            &risk_h,
            &self.risk_fc2_wt,
            Some(&self.risk_fc2_b),
            risk_hid,
            32,
            &mut rr,
        );

        let mut log1p_up_q50 = [0.0f32; 4];
        let mut log1p_up_q80 = [0.0f32; 4];
        let mut log1p_dn_q50 = [0.0f32; 4];
        let mut log1p_dn_q80 = [0.0f32; 4];
        let mut up_q50_bps = [0.0f32; 4];
        let mut up_q80_bps = [0.0f32; 4];
        let mut dn_q50_bps = [0.0f32; 4];
        let mut dn_q80_bps = [0.0f32; 4];
        let mut pred_mfe_q50_bps = [0.0f32; 4];
        let mut pred_mae_q80_bps = [0.0f32; 4];
        let mut raw_liq_logits = [[0.0f32; 4]; 4];

        // Exact mirror of `mesofm_v2_5_numpy_ref.py:899,905-908` (`float64` scalar `log1p`/`expm1` cast back to `f32`)
        for j in 0..4 {
            let log1p_atr_prior = f64::from(0.60f32 * atr_scale[j]).ln_1p() as f32;
            let l_u50 = (log1p_atr_prior + rr[j]).clamp(0.0f32, self.log1p_exc_max);
            let l_u80 = (l_u50 + softplus_f32_v25(rr[4 + j])).clamp(0.0f32, self.log1p_exc_max);
            let l_d50 = (log1p_atr_prior + rr[8 + j]).clamp(0.0f32, self.log1p_exc_max);
            let l_d80 = (l_d50 + softplus_f32_v25(rr[12 + j])).clamp(0.0f32, self.log1p_exc_max);

            log1p_up_q50[j] = l_u50;
            log1p_up_q80[j] = l_u80;
            log1p_dn_q50[j] = l_d50;
            log1p_dn_q80[j] = l_d80;

            up_q50_bps[j] = f64::from(l_u50).exp_m1() as f32;
            up_q80_bps[j] = f64::from(l_u80).exp_m1() as f32;
            dn_q50_bps[j] = f64::from(l_d50).exp_m1() as f32;
            dn_q80_bps[j] = f64::from(l_d80).exp_m1() as f32;

            pred_mfe_q50_bps[j] = if mu_ret_bps[j] >= 0.0 {
                up_q50_bps[j]
            } else {
                dn_q50_bps[j]
            };
            pred_mae_q80_bps[j] = if mu_ret_bps[j] >= 0.0 {
                dn_q80_bps[j]
            } else {
                up_q80_bps[j]
            };

            let vp100 = 2.0f32 * (atr_scale[j] / 55.0f32).clamp(0.10f32, 6.0f32).ln();
            let vp50 = 2.0f32 * (atr_scale[j] / 110.0f32).clamp(0.10f32, 6.0f32).ln();
            let base = 16 + j * 4;
            raw_liq_logits[j] = [
                rr[base] + vp100,
                rr[base + 1] + vp100,
                rr[base + 2] + vp50,
                rr[base + 3] + vp50,
            ];
        }

        let mut raw_log_t = [0.0f32; 1];
        linear_f32_v25(
            &z_regime,
            &self.liq_temp_wt,
            Some(&self.liq_temp_b),
            Z_REGIME_DIM_V25,
            1,
            &mut raw_log_t,
        );
        let liq_temp = raw_log_t[0]
            .clamp(self.liq_log_temp_min, self.liq_log_temp_max)
            .exp();
        let mut liq_bias = [0.0f32; 4];
        linear_f32_v25(
            &z_regime,
            &self.liq_bias_wt,
            Some(&self.liq_bias_b),
            Z_REGIME_DIM_V25,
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
                liq_probs[j][col] = sigmoid_f32_v25(lg);
            }
        }

        // Head 3: Extreme Toxic-Flow Breakout Logits
        let tox_hid = self.tox_fc1_b.len(); // 32
        let mut tox_h = vec![0.0f32; tox_hid];
        linear_f32_v25(
            &h,
            &self.tox_fc1_wt,
            Some(&self.tox_fc1_b),
            Z_MESO_DIM_V25,
            tox_hid,
            &mut tox_h,
        );
        for v in tox_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut pred_toxic_logits = [0.0f32; 2];
        linear_f32_v25(
            &tox_h,
            &self.tox_fc2_wt,
            Some(&self.tox_fc2_b),
            tox_hid,
            2,
            &mut pred_toxic_logits,
        );
        let p_tox = [
            sigmoid_f32_v25(pred_toxic_logits[0]),
            sigmoid_f32_v25(pred_toxic_logits[1]),
        ];

        // Head 4: 15m Bidirectional Whipsaw Head + Conditional Calibrator
        let atr_inv = 1.0f32 / atr15_bps.max(5.0f32);
        let u50_15 = (up_q50_bps[1] * atr_inv).clamp(0.0f32, 6.0f32);
        let d50_15 = (dn_q50_bps[1] * atr_inv).clamp(0.0f32, 6.0f32);
        let u80_15 = (up_q80_bps[1] * atr_inv).clamp(0.0f32, 8.0f32);
        let d80_15 = (dn_q80_bps[1] * atr_inv).clamp(0.0f32, 8.0f32);
        let min80_15 = u80_15.min(d80_15);
        let sig15_r = (sigma_ret_bps[1] * atr_inv).clamp(0.0f32, 8.0f32);
        let abs_ze15 = (z_edge_h[1].abs() * 4.0f32).clamp(0.0f32, 6.0f32);
        let chop15 = x15_last[33].clamp(0.0f32, 1.0f32);

        let mut whip_in = [0.0f32; 99];
        whip_in[0..91].copy_from_slice(&h_vol);
        whip_in[91] = u50_15;
        whip_in[92] = d50_15;
        whip_in[93] = u80_15;
        whip_in[94] = d80_15;
        whip_in[95] = min80_15;
        whip_in[96] = sig15_r;
        whip_in[97] = abs_ze15;
        whip_in[98] = chop15;

        let whip_hid = self.whip_fc1_b.len(); // 48
        let mut whip_pre = vec![0.0f32; whip_hid];
        linear_f32_v25(
            &whip_in,
            &self.whip_fc1_wt,
            Some(&self.whip_fc1_b),
            99,
            whip_hid,
            &mut whip_pre,
        );
        let mut whip_h = vec![0.0f32; whip_hid];
        layernorm_f32_v25(
            &whip_pre,
            &self.whip_norm1_w,
            &self.whip_norm1_b,
            &mut whip_h,
        );
        for v in whip_h.iter_mut() {
            *v = silu_f32_v25(*v);
        }
        let mut raw_whip_arr = [0.0f32; 1];
        linear_f32_v25(
            &whip_h,
            &self.whip_fc2_wt,
            Some(&self.whip_fc2_b),
            whip_hid,
            1,
            &mut raw_whip_arr,
        );
        let raw_whipsaw_logit = raw_whip_arr[0];

        let mut whip_cal_in = [0.0f32; 24];
        whip_cal_in[0..16].copy_from_slice(&z_regime);
        whip_cal_in[16..24].copy_from_slice(rwa_gap8);

        let mut raw_w_log_t = [0.0f32; 1];
        linear_f32_v25(
            &whip_cal_in,
            &self.whip_temp_wt,
            Some(&self.whip_temp_b),
            24,
            1,
            &mut raw_w_log_t,
        );
        let whipsaw_temp = raw_w_log_t[0]
            .clamp(self.whip_log_temp_min, self.whip_log_temp_max)
            .exp();
        let mut raw_w_bias = [0.0f32; 1];
        linear_f32_v25(
            &whip_cal_in,
            &self.whip_bias_wt,
            Some(&self.whip_bias_b),
            24,
            1,
            &mut raw_w_bias,
        );
        let whipsaw_bias = raw_w_bias[0].clamp(-self.whip_bias_clip, self.whip_bias_clip);
        let pred_whipsaw_logit = (raw_whipsaw_logit + whipsaw_bias) / whipsaw_temp;
        let p_whipsaw = sigmoid_f32_v25(pred_whipsaw_logit);

        MesoFMV25Output {
            z_regime,
            z_meso,
            mu_ret_bps,
            sigma_ret_bps,
            z_edge_h,
            log1p_up_q50,
            log1p_up_q80,
            log1p_dn_q50,
            log1p_dn_q80,
            up_q50_bps,
            up_q80_bps,
            dn_q50_bps,
            dn_q80_bps,
            pred_mfe_q50_bps,
            pred_mae_q80_bps,
            raw_liq_logits,
            pred_liq_logits,
            pred_toxic_logits,
            raw_whipsaw_logit,
            pred_whipsaw_logit,
            p_whipsaw,
            // Horizons are [5m, 15m, 30m, 60m]: index 3 is 60m (1h)!
            p_liq50_1h: [liq_probs[3][2], liq_probs[3][3]],
            p_liq100_1h: [liq_probs[3][0], liq_probs[3][1]],
            p_tox,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. MesoV25EntryFiLMSocket (`coupling_v2_5_frozen.npz`, 7,487 params)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EntryFiLMOutput {
    pub v_entry_usdt: f32,
    pub gamma: [f32; H2_DIM_V25],
    pub beta: [f32; H2_DIM_V25],
    pub p_win: f32,
    pub p_tail_loss: f32,
    pub aux_logits: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct MesoV25EntryFiLMSocket {
    h2_mean: [f32; H2_DIM_V25],
    h2_std: [f32; H2_DIM_V25],
    h2_vt8_wt: Vec<f32>, // (64, 8)
    cond_mean: [f32; ENTRY_COND_SCALAR_DIM_V25],
    cond_std: [f32; ENTRY_COND_SCALAR_DIM_V25],

    d_zm_dir: usize,
    d_zm_abs: usize,
    d_cond_hid: usize,
    d_micro_out: usize,

    zm_dir_wt: Vec<f32>,
    zm_abs_wt: Vec<f32>,
    zm_abs_b: Vec<f32>,

    cond_fc_wt: Vec<f32>,
    cond_fc_b: Vec<f32>,
    cond_ln_w: Vec<f32>,
    cond_ln_b: Vec<f32>,

    film_gen_wt: Vec<f32>,
    film_gen_b: Vec<f32>,

    micro_proj_wt: Vec<f32>,
    micro_proj_b: Vec<f32>,
    micro_ln_w: Vec<f32>,
    micro_ln_b: Vec<f32>,

    readout_wt: Vec<f32>,
    readout_b: Vec<f32>,
    cond_skip_wt: Vec<f32>,
    cond_skip_b: Vec<f32>,

    aux_head_wt: Vec<f32>,
    aux_head_b: Vec<f32>,
}

impl MesoV25EntryFiLMSocket {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let p = "entry_film__";
        let (_, _, h2_vt8_wt) = load_weight_transposed(z, &format!("{p}h2_vt8"))?;
        let (_, d_zm_dir, zm_dir_wt) = load_weight_transposed(z, &format!("{p}zm_dir_proj.weight"))?;
        let (_, d_zm_abs, zm_abs_wt) = load_weight_transposed(z, &format!("{p}zm_abs_proj.weight"))?;
        let zm_abs_b = load_vec_f32(z, &format!("{p}zm_abs_proj.bias"))?;

        let (_, d_cond_hid, cond_fc_wt) = load_weight_transposed(z, &format!("{p}cond_fc.weight"))?;
        let cond_fc_b = load_vec_f32(z, &format!("{p}cond_fc.bias"))?;
        let cond_ln_w = load_vec_f32(z, &format!("{p}cond_ln.weight"))?;
        let cond_ln_b = load_vec_f32(z, &format!("{p}cond_ln.bias"))?;

        let (_, _, film_gen_wt) = load_weight_transposed(z, &format!("{p}film_gen.weight"))?;
        let film_gen_b = load_vec_f32(z, &format!("{p}film_gen.bias"))?;

        let (_, d_micro_out, micro_proj_wt) =
            load_weight_transposed(z, &format!("{p}micro_proj.weight"))?;
        let micro_proj_b = load_vec_f32(z, &format!("{p}micro_proj.bias"))?;
        let micro_ln_w = load_vec_f32(z, &format!("{p}micro_ln.weight"))?;
        let micro_ln_b = load_vec_f32(z, &format!("{p}micro_ln.bias"))?;

        let (_, _, readout_wt) = load_weight_transposed(z, &format!("{p}readout.weight"))?;
        let readout_b = load_vec_f32(z, &format!("{p}readout.bias"))?;
        let (_, _, cond_skip_wt) = load_weight_transposed(z, &format!("{p}cond_skip.weight"))?;
        let cond_skip_b = load_vec_f32(z, &format!("{p}cond_skip.bias"))?;

        let (_, _, aux_head_wt) = load_weight_transposed(z, &format!("{p}aux_head.weight"))?;
        let aux_head_b = load_vec_f32(z, &format!("{p}aux_head.bias"))?;

        Ok(Self {
            h2_mean: copy_fixed(z, &format!("{p}h2_mean"))?,
            h2_std: copy_fixed(z, &format!("{p}h2_std"))?,
            h2_vt8_wt,
            cond_mean: copy_fixed(z, &format!("{p}cond_mean"))?,
            cond_std: copy_fixed(z, &format!("{p}cond_std"))?,
            d_zm_dir,
            d_zm_abs,
            d_cond_hid,
            d_micro_out,
            zm_dir_wt,
            zm_abs_wt,
            zm_abs_b,
            cond_fc_wt,
            cond_fc_b,
            cond_ln_w,
            cond_ln_b,
            film_gen_wt,
            film_gen_b,
            micro_proj_wt,
            micro_proj_b,
            micro_ln_w,
            micro_ln_b,
            readout_wt,
            readout_b,
            cond_skip_wt,
            cond_skip_b,
            aux_head_wt,
            aux_head_b,
        })
    }

    pub fn forward_one(
        &self,
        h2_penult: &[f32; H2_DIM_V25],
        side: Side,
        micro_prob3: &[f32; MICRO_PROB_FEAT_DIM_V25],
        z_meso_v25: &[f32; Z_MESO_DIM_V25],
        z_regime_v25: &[f32; Z_REGIME_DIM_V25],
        cond24: &[f32; ENTRY_COND_SCALAR_DIM_V25],
    ) -> EntryFiLMOutput {
        let sd = side.sign_f32();
        let mut x_micro_dir = [0.0f32; H2_DIM_V25];
        for i in 0..H2_DIM_V25 {
            x_micro_dir[i] = (sd * ((h2_penult[i] - self.h2_mean[i]) / self.h2_std[i]))
                .clamp(-6.0f32, 6.0f32);
        }
        let mut c24_n = [0.0f32; ENTRY_COND_SCALAR_DIM_V25];
        for i in 0..ENTRY_COND_SCALAR_DIM_V25 {
            c24_n[i] = ((cond24[i] - self.cond_mean[i]) / self.cond_std[i]).clamp(-5.0f32, 5.0f32);
        }

        let mut sd_zm = [0.0f32; Z_MESO_DIM_V25];
        let mut abs_zm = [0.0f32; Z_MESO_DIM_V25];
        for i in 0..Z_MESO_DIM_V25 {
            sd_zm[i] = sd * z_meso_v25[i];
            abs_zm[i] = z_meso_v25[i].abs();
        }

        let c_in_dim = self.d_zm_dir + self.d_zm_abs + Z_REGIME_DIM_V25 + ENTRY_COND_SCALAR_DIM_V25;
        let mut c_in = vec![0.0f32; c_in_dim];
        linear_f32_v25(
            &sd_zm,
            &self.zm_dir_wt,
            None,
            Z_MESO_DIM_V25,
            self.d_zm_dir,
            &mut c_in[0..self.d_zm_dir],
        );
        for v in &mut c_in[0..self.d_zm_dir] {
            *v = v.tanh();
        }

        let off1 = self.d_zm_dir;
        linear_f32_v25(
            &abs_zm,
            &self.zm_abs_wt,
            Some(&self.zm_abs_b),
            Z_MESO_DIM_V25,
            self.d_zm_abs,
            &mut c_in[off1..off1 + self.d_zm_abs],
        );
        for v in &mut c_in[off1..off1 + self.d_zm_abs] {
            *v = silu_f32_v25(*v);
        }

        let off2 = off1 + self.d_zm_abs;
        c_in[off2..off2 + Z_REGIME_DIM_V25].copy_from_slice(z_regime_v25);
        c_in[off2 + Z_REGIME_DIM_V25..c_in_dim].copy_from_slice(&c24_n);

        let mut cond_pre = vec![0.0f32; self.d_cond_hid];
        linear_f32_v25(
            &c_in,
            &self.cond_fc_wt,
            Some(&self.cond_fc_b),
            c_in_dim,
            self.d_cond_hid,
            &mut cond_pre,
        );
        let mut h_cond = vec![0.0f32; self.d_cond_hid];
        layernorm_f32_v25(&cond_pre, &self.cond_ln_w, &self.cond_ln_b, &mut h_cond);
        for v in h_cond.iter_mut() {
            *v = silu_f32_v25(*v);
        }

        let mut gb = [0.0f32; 2 * H2_DIM_V25];
        linear_f32_v25(
            &h_cond,
            &self.film_gen_wt,
            Some(&self.film_gen_b),
            self.d_cond_hid,
            2 * H2_DIM_V25,
            &mut gb,
        );

        let mut gamma = [0.0f32; H2_DIM_V25];
        let mut beta = [0.0f32; H2_DIM_V25];
        let mut h2_mod = [0.0f32; H2_DIM_V25];
        for i in 0..H2_DIM_V25 {
            gamma[i] = 1.0f32 + gb[i].tanh();
            beta[i] = 0.25f32 * gb[H2_DIM_V25 + i].tanh();
            h2_mod[i] = x_micro_dir[i] * gamma[i] + beta[i];
        }

        let mut h2_mod_pc = [0.0f32; 8];
        linear_f32_v25(&h2_mod, &self.h2_vt8_wt, None, H2_DIM_V25, 8, &mut h2_mod_pc);

        let mut micro_pre = vec![0.0f32; self.d_micro_out];
        linear_f32_v25(
            &h2_mod,
            &self.micro_proj_wt,
            Some(&self.micro_proj_b),
            H2_DIM_V25,
            self.d_micro_out,
            &mut micro_pre,
        );
        let mut u_micro = vec![0.0f32; self.d_micro_out];
        layernorm_f32_v25(&micro_pre, &self.micro_ln_w, &self.micro_ln_b, &mut u_micro);
        for v in u_micro.iter_mut() {
            *v = silu_f32_v25(*v);
        }

        let r_in_dim = 8 + self.d_micro_out + MICRO_PROB_FEAT_DIM_V25 + self.d_cond_hid + ENTRY_COND_SCALAR_DIM_V25;
        let mut r_in = vec![0.0f32; r_in_dim];
        let mut pos = 0usize;
        r_in[pos..pos + 8].copy_from_slice(&h2_mod_pc);
        pos += 8;
        r_in[pos..pos + self.d_micro_out].copy_from_slice(&u_micro);
        pos += self.d_micro_out;
        r_in[pos..pos + MICRO_PROB_FEAT_DIM_V25].copy_from_slice(micro_prob3);
        pos += MICRO_PROB_FEAT_DIM_V25;
        r_in[pos..pos + self.d_cond_hid].copy_from_slice(&h_cond);
        pos += self.d_cond_hid;
        r_in[pos..r_in_dim].copy_from_slice(&c24_n);

        let mut rd_out = [0.0f32; 1];
        let mut sk_out = [0.0f32; 1];
        linear_f32_v25(
            &r_in,
            &self.readout_wt,
            Some(&self.readout_b),
            r_in_dim,
            1,
            &mut rd_out,
        );
        linear_f32_v25(
            &c24_n,
            &self.cond_skip_wt,
            Some(&self.cond_skip_b),
            ENTRY_COND_SCALAR_DIM_V25,
            1,
            &mut sk_out,
        );
        let v_entry_usdt = rd_out[0] + sk_out[0];

        let aux_in_dim = self.d_cond_hid + 8 + self.d_micro_out;
        let mut aux_in = vec![0.0f32; aux_in_dim];
        aux_in[0..self.d_cond_hid].copy_from_slice(&h_cond);
        aux_in[self.d_cond_hid..self.d_cond_hid + 8].copy_from_slice(&h2_mod_pc);
        aux_in[self.d_cond_hid + 8..aux_in_dim].copy_from_slice(&u_micro);

        let mut aux_logits = [0.0f32; 2];
        linear_f32_v25(
            &aux_in,
            &self.aux_head_wt,
            Some(&self.aux_head_b),
            aux_in_dim,
            2,
            &mut aux_logits,
        );

        EntryFiLMOutput {
            v_entry_usdt,
            gamma,
            beta,
            p_win: sigmoid_f32_v25(aux_logits[0]),
            p_tail_loss: sigmoid_f32_v25(aux_logits[1]),
            aux_logits,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_candidate(
        &self,
        h2_0: &[f32; H2_DIM_V25],
        probs_0: &[f32; 3],
        side: Side,
        fee_bp: f64,
        spread_bp: f64,
        pkt: &super::stepper::MesoV25Packet,
    ) -> Result<(f64, EntryFiLMOutput, [f32; ENTRY_COND_SCALAR_DIM_V25]), V25Error> {
        let mp3 = build_micro_prob_features_3(probs_0, side)?;
        let c24 = build_entry_film_cond_24(
            &pkt.z_edge_h,
            &pkt.up_q50,
            &pkt.up_q80,
            &pkt.dn_q50,
            &pkt.dn_q80,
            &pkt.xsec10,
            &pkt.rwa_gap8,
            pkt.p_whipsaw,
            &pkt.p_liq50_1h,
            &pkt.p_tox,
            fee_bp,
            spread_bp,
            side,
        )?;
        let out = self.forward_one(h2_0, side, &mp3, &pkt.z_meso, &pkt.z_regime, &c24);
        Ok((f64::from(out.v_entry_usdt), out, c24))
    }
}

// ---------------------------------------------------------------------------
// 3. MesoV25LifecycleQSocket (`coupling_v2_5_frozen.npz`, 9,230 params, Frozen Prior)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MesoV25LifecycleQSocket {
    pub h2_dim: usize,
    pub lc_dim: usize,
    pub env_dim: usize,
    pub clip_margin: f32,
    pub d_dir: usize,
    pub d_reg: usize,
    d_ctx: usize,
    d_fc1: usize,
    d_fc2: usize,

    proj_dir_wt: Vec<f32>,
    proj_reg_wt: Vec<f32>,
    proj_reg_b: Vec<f32>,

    ctx_fc_wt: Vec<f32>,
    ctx_fc_b: Vec<f32>,
    ctx_ln_w: Vec<f32>,
    ctx_ln_b: Vec<f32>,

    dir_film_wt: Vec<f32>,
    dir_film_b: Vec<f32>,

    fc1_wt: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,

    fc2_wt: Vec<f32>,
    fc2_b: Vec<f32>,

    adv_head_wt: Vec<f32>,
    adv_head_b: Vec<f32>,
    skip_head_wt: Vec<f32>,
    skip_head_b: Vec<f32>,

    non_close_mask: [f32; NUM_ACTIONS_V25],
    action_prior: [f32; NUM_ACTIONS_V25],
    frozen: bool,
}

impl MesoV25LifecycleQSocket {
    pub fn from_npz(z: &NpzArchive) -> Result<Self, NpzError> {
        let p = "q_sock_v25__";
        let cfg: Value = serde_json::from_str(z.get_str(&format!("{p}config_json"))?).map_err(
            |err| NpzError::Npy {
                name: format!("{p}config_json"),
                reason: err.to_string(),
            },
        )?;

        let (_, d_dir, proj_dir_wt) = load_weight_transposed(z, &format!("{p}proj_dir.weight"))?;
        let (_, d_reg, proj_reg_wt) = load_weight_transposed(z, &format!("{p}proj_reg.weight"))?;
        let proj_reg_b = load_vec_f32(z, &format!("{p}proj_reg.bias"))?;

        let (_, d_ctx, ctx_fc_wt) = load_weight_transposed(z, &format!("{p}ctx_fc.weight"))?;
        let ctx_fc_b = load_vec_f32(z, &format!("{p}ctx_fc.bias"))?;
        let ctx_ln_w = load_vec_f32(z, &format!("{p}ctx_ln.weight"))?;
        let ctx_ln_b = load_vec_f32(z, &format!("{p}ctx_ln.bias"))?;

        let (_, _, dir_film_wt) = load_weight_transposed(z, &format!("{p}dir_film.weight"))?;
        let dir_film_b = load_vec_f32(z, &format!("{p}dir_film.bias"))?;

        let (_, d_fc1, fc1_wt) = load_weight_transposed(z, &format!("{p}fc1.weight"))?;
        let fc1_b = load_vec_f32(z, &format!("{p}fc1.bias"))?;
        let ln1_w = load_vec_f32(z, &format!("{p}ln1.weight"))?;
        let ln1_b = load_vec_f32(z, &format!("{p}ln1.bias"))?;

        let (_, d_fc2, fc2_wt) = load_weight_transposed(z, &format!("{p}fc2.weight"))?;
        let fc2_b = load_vec_f32(z, &format!("{p}fc2.bias"))?;

        let (_, _, adv_head_wt) = load_weight_transposed(z, &format!("{p}adv_head.weight"))?;
        let adv_head_b = load_vec_f32(z, &format!("{p}adv_head.bias"))?;
        let (_, _, skip_head_wt) = load_weight_transposed(z, &format!("{p}skip_head.weight"))?;
        let skip_head_b = load_vec_f32(z, &format!("{p}skip_head.bias"))?;

        Ok(Self {
            h2_dim: cfg["h2_dim"].as_u64().unwrap_or(64) as usize,
            lc_dim: cfg["lc_dim"].as_u64().unwrap_or(16) as usize,
            env_dim: cfg["env_dim"].as_u64().unwrap_or(12) as usize,
            clip_margin: cfg["clip_margin"].as_f64().unwrap_or(10.0) as f32,
            d_dir,
            d_reg,
            d_ctx,
            d_fc1,
            d_fc2,
            proj_dir_wt,
            proj_reg_wt,
            proj_reg_b,
            ctx_fc_wt,
            ctx_fc_b,
            ctx_ln_w,
            ctx_ln_b,
            dir_film_wt,
            dir_film_b,
            fc1_wt,
            fc1_b,
            ln1_w,
            ln1_b,
            fc2_wt,
            fc2_b,
            adv_head_wt,
            adv_head_b,
            skip_head_wt,
            skip_head_b,
            non_close_mask: copy_fixed(z, &format!("{p}non_close_mask"))?,
            action_prior: copy_fixed(z, &format!("{p}action_prior"))?,
            frozen: true,
        })
    }

    #[inline]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    #[inline]
    pub fn non_close_mask(&self) -> [f32; NUM_ACTIONS_V25] {
        self.non_close_mask
    }

    #[inline]
    pub fn action_prior(&self) -> [f32; NUM_ACTIONS_V25] {
        self.action_prior
    }

    /// Frozen prior immutability guard (P2-4): always returns `Err(V25Error::FrozenImmutable)` on frozen sockets.
    pub fn set_action_prior(&mut self, prior: [f32; NUM_ACTIONS_V25]) -> Result<(), V25Error> {
        if self.frozen {
            return Err(V25Error::FrozenImmutable(
                "cannot call set_action_prior on a frozen MesoV25LifecycleQSocket".to_string(),
            ));
        }
        if prior.iter().any(|v| !v.is_finite()) {
            return Err(V25Error::NonFiniteInput(
                "non-finite action_prior".to_string(),
            ));
        }
        self.action_prior = prior;
        Ok(())
    }

    /// Precompute `(z_dir_raw [16], z_reg [16])` for a single 1Hz MicroFM `h2_penult [64]` vector
    /// (zero heap allocation).
    #[inline]
    pub fn precompute_h2_one(&self, h2_64: &[f32; H2_DIM_V25]) -> ([f32; 16], [f32; 16]) {
        let mut z_dir_raw = [0.0f32; 16];
        let mut z_reg = [0.0f32; 16];
        linear_f32_v25(
            h2_64,
            &self.proj_dir_wt,
            None,
            H2_DIM_V25,
            self.d_dir,
            &mut z_dir_raw[..self.d_dir],
        );
        for v in &mut z_dir_raw[..self.d_dir] {
            *v = v.tanh();
        }
        linear_f32_v25(
            h2_64,
            &self.proj_reg_wt,
            Some(&self.proj_reg_b),
            H2_DIM_V25,
            self.d_reg,
            &mut z_reg[..self.d_reg],
        );
        for v in &mut z_reg[..self.d_reg] {
            *v = silu_f32_v25(*v);
        }
        (z_dir_raw, z_reg)
    }

    pub fn precompute_episode_h2(
        &self,
        h2_seq: &[[f32; H2_DIM_V25]],
    ) -> (Vec<[f32; 16]>, Vec<[f32; 16]>) {
        let mut zd = Vec::with_capacity(h2_seq.len());
        let mut zr = Vec::with_capacity(h2_seq.len());
        for h2 in h2_seq {
            let (d, r) = self.precompute_h2_one(h2);
            zd.push(d);
            zr.push(r);
        }
        (zd, zr)
    }

    /// Zero-heap-allocation stack-resident single-step Q-value evaluation matching
    /// `PureNumpyMesoV25LifecycleQSocket.predict_q_step` (`coupling_v2_5_numpy_ref.py:893-923`).
    pub fn predict_q_step(
        &self,
        z_dir_raw_t: &[f32; 16],
        z_reg_t: &[f32; 16],
        lc_16: &[f32; LC_CLEAN_DIM_V25],
        meso_env_12: &[f32; MESO_ENV_DIM_V25],
    ) -> Result<[f32; NUM_ACTIONS_V25], V25Error> {
        let lc_c = sanitize_lc16_zero_group_id_v25(lc_16);
        let side = Side::try_from_f32(lc_c[0])?;
        let sd = side.sign_f32();

        let mut z_dir = [0.0f32; 16];
        for j in 0..self.d_dir {
            z_dir[j] = sd * z_dir_raw_t[j];
        }

        let mut ctx_in = [0.0f32; LC_CLEAN_DIM_V25 + MESO_ENV_DIM_V25]; // 28
        ctx_in[0..LC_CLEAN_DIM_V25].copy_from_slice(&lc_c);
        ctx_in[LC_CLEAN_DIM_V25..LC_CLEAN_DIM_V25 + MESO_ENV_DIM_V25].copy_from_slice(meso_env_12);

        let mut ctx_pre = [0.0f32; 24];
        linear_f32_v25(
            &ctx_in,
            &self.ctx_fc_wt,
            Some(&self.ctx_fc_b),
            28,
            self.d_ctx,
            &mut ctx_pre[..self.d_ctx],
        );
        let mut h_ctx = [0.0f32; 24];
        layernorm_f32_v25(
            &ctx_pre[..self.d_ctx],
            &self.ctx_ln_w,
            &self.ctx_ln_b,
            &mut h_ctx[..self.d_ctx],
        );
        for v in &mut h_ctx[..self.d_ctx] {
            *v = silu_f32_v25(*v);
        }

        let mut gb = [0.0f32; 32];
        linear_f32_v25(
            &h_ctx[..self.d_ctx],
            &self.dir_film_wt,
            Some(&self.dir_film_b),
            self.d_ctx,
            2 * self.d_dir,
            &mut gb[..2 * self.d_dir],
        );

        let mut z_dir_mod = [0.0f32; 16];
        for j in 0..self.d_dir {
            z_dir_mod[j] =
                z_dir[j] * (1.0f32 + gb[j].tanh()) + 0.25f32 * gb[self.d_dir + j].tanh();
        }

        // u = [z_dir_mod(16), z_reg(16), h_ctx(24), lc_c(16), env(12)] = 84
        let u_dim = self.d_dir + self.d_reg + self.d_ctx + LC_CLEAN_DIM_V25 + MESO_ENV_DIM_V25;
        let mut u = [0.0f32; 84];
        let mut off = 0usize;
        u[off..off + self.d_dir].copy_from_slice(&z_dir_mod[..self.d_dir]);
        off += self.d_dir;
        u[off..off + self.d_reg].copy_from_slice(&z_reg_t[..self.d_reg]);
        off += self.d_reg;
        u[off..off + self.d_ctx].copy_from_slice(&h_ctx[..self.d_ctx]);
        off += self.d_ctx;
        u[off..off + LC_CLEAN_DIM_V25].copy_from_slice(&lc_c);
        off += LC_CLEAN_DIM_V25;
        u[off..off + MESO_ENV_DIM_V25].copy_from_slice(meso_env_12);

        let mut h1_pre = [0.0f32; 48];
        linear_f32_v25(
            &u[..u_dim],
            &self.fc1_wt,
            Some(&self.fc1_b),
            u_dim,
            self.d_fc1,
            &mut h1_pre[..self.d_fc1],
        );
        let mut h1 = [0.0f32; 48];
        layernorm_f32_v25(
            &h1_pre[..self.d_fc1],
            &self.ln1_w,
            &self.ln1_b,
            &mut h1[..self.d_fc1],
        );
        for v in &mut h1[..self.d_fc1] {
            *v = silu_f32_v25(*v);
        }

        let mut h2 = [0.0f32; 24];
        linear_f32_v25(
            &h1[..self.d_fc1],
            &self.fc2_wt,
            Some(&self.fc2_b),
            self.d_fc1,
            self.d_fc2,
            &mut h2[..self.d_fc2],
        );
        for v in &mut h2[..self.d_fc2] {
            *v = silu_f32_v25(*v);
        }

        let mut ah_out = [0.0f32; NUM_ACTIONS_V25];
        let mut sk_out = [0.0f32; NUM_ACTIONS_V25];
        linear_f32_v25(
            &h2[..self.d_fc2],
            &self.adv_head_wt,
            Some(&self.adv_head_b),
            self.d_fc2,
            NUM_ACTIONS_V25,
            &mut ah_out,
        );
        linear_f32_v25(
            &ctx_in,
            &self.skip_head_wt,
            Some(&self.skip_head_b),
            28,
            NUM_ACTIONS_V25,
            &mut sk_out,
        );

        let stacks = lc_c[6].clamp(0.2f32, 1.0f32) * 5.0f32;
        let init_m = self.clip_margin * stacks;
        let q_anchor = lc_c[15] * init_m;

        let mut q_out = [0.0f32; NUM_ACTIONS_V25];
        for a in 0..NUM_ACTIONS_V25 {
            let raw_adv = ah_out[a] + sk_out[a] + self.action_prior[a];
            let adv = raw_adv * self.non_close_mask[a];
            q_out[a] = q_anchor + init_m * adv;
        }
        Ok(q_out)
    }

    pub fn forward_one(
        &self,
        h2_64: &[f32; H2_DIM_V25],
        lc_16: &[f32; LC_CLEAN_DIM_V25],
        meso_env_12: &[f32; MESO_ENV_DIM_V25],
    ) -> Result<[f32; NUM_ACTIONS_V25], V25Error> {
        let (zd, zr) = self.precompute_h2_one(h2_64);
        self.predict_q_step(&zd, &zr, lc_16, meso_env_12)
    }
}
