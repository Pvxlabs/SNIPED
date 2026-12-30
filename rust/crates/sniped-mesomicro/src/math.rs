//! Pure-safe-Rust mathematical primitives matching `numpy_models_v2.py` (< 1e-6 parity).

/// Abramowitz & Stegun 7.1.26 float64 `erf(x)` with exact `erf(0.0) == 0.0`.
/// Exact mirror of `np_erf_f64` in `numpy_models_v2.py`.
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-(ax * ax).min(700.0)).exp();
    if x >= 0.0 {
        y
    } else {
        -y
    }
}

/// Exact mirror of `np_gelu` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
pub fn gelu_f32(x: f32) -> f32 {
    let x64 = f64::from(x);
    (0.5 * x64 * (1.0 + erf_f64(x64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Exact mirror of `np_silu` (`x / (1 + exp(-clip(x, -80, 80)))`).
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    let x64 = f64::from(x);
    let sig = 1.0 / (1.0 + (-x64.clamp(-80.0, 80.0)).exp());
    (x64 * sig) as f32
}

/// Exact mirror of `np_sigmoid`.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    let x64 = f64::from(x);
    (1.0 / (1.0 + (-x64.clamp(-80.0, 80.0)).exp())) as f32
}

/// Exact mirror of `np_softplus`.
#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    let x64 = f64::from(x);
    (x64.max(0.0) + (-x64.abs()).exp().ln_1p()) as f32
}

/// Exact mirror of `np_softmax` along a 1D slice.
pub fn softmax_f32(x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    if x.is_empty() {
        return;
    }
    let mut mx = f64::NEG_INFINITY;
    for &v in x {
        let v64 = f64::from(v);
        if v64 > mx {
            mx = v64;
        }
    }
    let mut sum = 0.0f64;
    for &v in x {
        sum += (f64::from(v) - mx).exp();
    }
    let inv = 1.0 / sum;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = ((f64::from(v) - mx).exp() * inv) as f32;
    }
}

/// Exact mirror of `np_layernorm` (`eps = 1e-5`, float64 mean/variance accumulator).
pub fn layernorm_f32(x: &[f32], weight: &[f32], bias: &[f32], eps: f64, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(bias.len(), n);
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f64);
    let mut sum = 0.0f64;
    for &v in x {
        sum += f64::from(v);
    }
    let mu = sum * inv_n;
    let mut vsum = 0.0f64;
    for &v in x {
        let d = f64::from(v) - mu;
        vsum += d * d;
    }
    let inv_std = 1.0 / (vsum * inv_n + eps).sqrt();
    for i in 0..n {
        let normed = (f64::from(x[i]) - mu) * inv_std;
        out[i] = (normed * f64::from(weight[i]) + f64::from(bias[i])) as f32;
    }
}

/// Row-vector x row-major matrix multiply: `y[0..n] = x[0..k] @ w_t[k, n] + bias[0..n]`.
/// `w_t` has shape `(k, n)` stored contiguously in row-major order.
#[inline]
pub fn linear_row_f32(x: &[f32], w_t: &[f32], bias: Option<&[f32]>, k: usize, n: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), k);
    debug_assert_eq!(w_t.len(), k * n);
    debug_assert_eq!(out.len(), n);
    let mut acc = [0.0f64; 512];
    if n <= acc.len() {
        let acc_n = &mut acc[..n];
        for i in 0..k {
            let xi = f64::from(x[i]);
            if xi == 0.0 {
                continue;
            }
            let w_row = &w_t[i * n..(i + 1) * n];
            for (dst, &wv) in acc_n.iter_mut().zip(w_row.iter()) {
                *dst += xi * f64::from(wv);
            }
        }
        if let Some(b) = bias {
            for ((dst, &s), &bv) in out.iter_mut().zip(acc_n.iter()).zip(b[..n].iter()) {
                *dst = (s as f32) + bv;
            }
        } else {
            for (dst, &s) in out.iter_mut().zip(acc_n.iter()) {
                *dst = s as f32;
            }
        }
    } else {
        out.fill(0.0);
        for i in 0..k {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            let w_row = &w_t[i * n..(i + 1) * n];
            for (dst, &wv) in out.iter_mut().zip(w_row.iter()) {
                *dst += xi * wv;
            }
        }
        if let Some(b) = bias {
            for (dst, &bv) in out.iter_mut().zip(b[..n].iter()) {
                *dst += bv;
            }
        }
    }
}

/// Register-friendly 32-row SGEMM: `c[32, n] = a[32, k] @ b[k, n] (+ optional bias[n])`.
/// Processes 4 rows at a time so `b[k, n]` streams through L1 cache once instead of 32 times.
pub fn sgemm_32_f32(a: &[f32], b: &[f32], bias: Option<&[f32]>, k_dim: usize, n_dim: usize, c: &mut [f32]) {
    debug_assert_eq!(a.len(), 32 * k_dim);
    debug_assert_eq!(b.len(), k_dim * n_dim);
    debug_assert_eq!(c.len(), 32 * n_dim);

    for t0 in (0..32).step_by(4) {
        let (r0, rest) = c[t0 * n_dim..(t0 + 4) * n_dim].split_at_mut(n_dim);
        let (r1, rest) = rest.split_at_mut(n_dim);
        let (r2, r3) = rest.split_at_mut(n_dim);

        if let Some(bs) = bias {
            r0.copy_from_slice(&bs[..n_dim]);
            r1.copy_from_slice(&bs[..n_dim]);
            r2.copy_from_slice(&bs[..n_dim]);
            r3.copy_from_slice(&bs[..n_dim]);
        } else {
            r0.fill(0.0);
            r1.fill(0.0);
            r2.fill(0.0);
            r3.fill(0.0);
        }

        for k in 0..k_dim {
            let a0 = a[(t0) * k_dim + k];
            let a1 = a[(t0 + 1) * k_dim + k];
            let a2 = a[(t0 + 2) * k_dim + k];
            let a3 = a[(t0 + 3) * k_dim + k];
            let b_row = &b[k * n_dim..(k + 1) * n_dim];
            for j in 0..n_dim {
                let bv = b_row[j];
                r0[j] += a0 * bv;
                r1[j] += a1 * bv;
                r2[j] += a2 * bv;
                r3[j] += a3 * bv;
            }
        }
    }
}

#[inline]
pub fn clamp_d_finite(x: f64, lo: f64, hi: f64) -> f64 {
    if !x.is_finite() {
        0.0
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
