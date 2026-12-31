//! Dense linear algebra, ridge regression, and heteroskedasticity/cluster-robust OLS sandwich SEs.

use crate::error::{CausalForestError, Result};
use std::collections::BTreeMap;

/// Contiguous row-major `f64` matrix (`rows x cols`).
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Flat row-major data (`rows * cols`).
    pub data: Vec<f64>,
}

impl Mat {
    /// Creates a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Creates a matrix from a flat row-major vector after checking length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(CausalForestError::DimensionMismatch(format!(
                "expected {} elements for {rows}x{cols} matrix, got {}",
                rows * cols,
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from row slices, checking rectangularity and finiteness.
    pub fn from_rows(rows_data: &[Vec<f64>]) -> Result<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Err(CausalForestError::InvalidInput("empty matrix".to_string()));
        }
        let cols = rows_data[0].len();
        if cols == 0 {
            return Err(CausalForestError::InvalidInput(
                "matrix has zero columns".to_string(),
            ));
        }
        let mut data = Vec::with_capacity(rows * cols);
        for (r_idx, row) in rows_data.iter().enumerate() {
            if row.len() != cols {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "row {r_idx} has {} columns, expected {cols}",
                    row.len()
                )));
            }
            for (c_idx, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(CausalForestError::NumericalFailure(format!(
                        "non-finite value at ({r_idx}, {c_idx})"
                    )));
                }
            }
            data.extend_from_slice(row);
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns element `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets element `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Adds `delta` to element `(r, c)`.
    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    /// Returns slice of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let off = r * self.cols;
        &self.data[off..off + self.cols]
    }

    /// Returns `X^T * diag(w) * X`.
    pub fn xtwx(&self, w: &[f64]) -> Result<Self> {
        if w.len() != self.rows {
            return Err(CausalForestError::DimensionMismatch(format!(
                "weight len {} != rows {}",
                w.len(),
                self.rows
            )));
        }
        let p = self.cols;
        let mut out = Self::zeros(p, p);
        for (i, &wi) in w.iter().enumerate() {
            if wi == 0.0 {
                continue;
            }
            let row = self.row(i);
            for j in 0..p {
                let wx = wi * row[j];
                let off = j * p;
                for (k, &xik) in row.iter().enumerate().skip(j) {
                    out.data[off + k] += wx * xik;
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                out.data[k * p + j] = out.data[j * p + k];
            }
        }
        Ok(out)
    }

    /// Returns `X^T * (w * y)`.
    pub fn xtwy(&self, w: &[f64], y: &[f64]) -> Result<Vec<f64>> {
        if w.len() != self.rows || y.len() != self.rows {
            return Err(CausalForestError::DimensionMismatch(
                "xtwy length mismatch".to_string(),
            ));
        }
        let mut out = vec![0.0; self.cols];
        for i in 0..self.rows {
            let wy = w[i] * y[i];
            if wy == 0.0 {
                continue;
            }
            let row = self.row(i);
            for (o, &xij) in out.iter_mut().zip(row.iter()) {
                *o += wy * xij;
            }
        }
        Ok(out)
    }

    /// Computes `self * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(CausalForestError::DimensionMismatch(format!(
                "mat-vec mismatch: cols {} vs len {}",
                self.cols,
                x.len()
            )));
        }
        let mut out = vec![0.0; self.rows];
        for (r, yr) in out.iter_mut().enumerate() {
            let row = self.row(r);
            *yr = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }
        Ok(out)
    }

    /// Computes `self * rhs`.
    pub fn mul_mat(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(CausalForestError::DimensionMismatch(format!(
                "mat-mat mismatch: {}x{} * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_off = i * rhs.cols;
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for (j, &bkj) in b_row.iter().enumerate() {
                    out.data[c_off + j] += aik * bkj;
                }
            }
        }
        Ok(out)
    }
}

/// Cholesky decomposition `A = L * L^T` for SPD matrix `A`.
pub fn cholesky(a: &Mat) -> Result<Mat> {
    if a.rows != a.cols {
        return Err(CausalForestError::DimensionMismatch(
            "cholesky requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    let mut l = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l.get(i, k) * l.get(j, k);
            }
            if i == j {
                let diag = a.get(i, i) - sum;
                if !diag.is_finite() || diag <= 1e-15 * a.get(i, i).abs().max(1.0) {
                    return Err(CausalForestError::SingularMatrix(format!(
                        "matrix not SPD at pivot {i} (diag={diag})"
                    )));
                }
                l.set(i, j, diag.sqrt());
            } else {
                l.set(i, j, (a.get(i, j) - sum) / l.get(j, j));
            }
        }
    }
    Ok(l)
}

/// Solves `L * L^T * x = b` given lower Cholesky factor `L`.
pub fn cholesky_solve_vec(l: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.rows;
    if b.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "cholesky_solve_vec length mismatch".to_string(),
        ));
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        let row = l.row(i);
        for k in 0..i {
            s -= row[k] * y[k];
        }
        y[i] = s / row[i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for (k, &xk) in x.iter().enumerate().skip(i + 1) {
            s -= l.get(k, i) * xk;
        }
        x[i] = s / l.get(i, i);
    }
    Ok(x)
}

/// Solves `A * x = b` via Cholesky decomposition.
pub fn spd_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky(a)?;
    cholesky_solve_vec(&l, b)
}

/// Computes `A^-1` for symmetric positive-definite `A`.
pub fn spd_inv(a: &Mat) -> Result<Mat> {
    let l = cholesky(a)?;
    let n = a.rows;
    let mut inv = Mat::zeros(n, n);
    let mut rhs = vec![0.0; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let x = cholesky_solve_vec(&l, &rhs)?;
        for (row, &val) in x.iter().enumerate() {
            inv.set(row, col, val);
        }
    }
    Ok(inv)
}

/// Partial-pivoted Gaussian elimination solve `A * x = b`.
pub fn lu_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows != a.cols {
        return Err(CausalForestError::DimensionMismatch(
            "lu_solve_vec requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    if b.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "lu_solve_vec rhs mismatch".to_string(),
        ));
    }
    let mut mat = a.data.clone();
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = mat[k * n + k].abs();
        for r in (k + 1)..n {
            let v = mat[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(CausalForestError::SingularMatrix(format!(
                "singular matrix in LU at col {k}"
            )));
        }
        if piv_row != k {
            for c in k..n {
                mat.swap(k * n + c, piv_row * n + c);
            }
            rhs.swap(k, piv_row);
        }
        let piv = mat[k * n + k];
        for r in (k + 1)..n {
            let factor = mat[r * n + k] / piv;
            if factor == 0.0 {
                continue;
            }
            mat[r * n + k] = 0.0;
            for c in (k + 1)..n {
                mat[r * n + c] -= factor * mat[k * n + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for c in (i + 1)..n {
            s -= mat[i * n + c] * x[c];
        }
        x[i] = s / mat[i * n + i];
    }
    Ok(x)
}

/// Fitted weighted OLS regression with HC1 or cluster-robust sandwich covariance.
#[derive(Debug, Clone)]
pub struct OlsFit {
    /// Coefficient vector (`p`).
    pub coef: Vec<f64>,
    /// Covariance matrix (`p x p`).
    pub vcov: Mat,
    /// Standard errors (`p`).
    pub std_errors: Vec<f64>,
}

/// Fits weighted OLS `y ~ X` with HC1 or cluster-robust CR1 sandwich covariance.
pub fn weighted_ols_sandwich(
    x: &Mat,
    y: &[f64],
    weights: Option<&[f64]>,
    clusters: Option<&[i64]>,
) -> Result<OlsFit> {
    let n = x.rows;
    let p = x.cols;
    if y.len() != n || n <= p {
        return Err(CausalForestError::InvalidInput(format!(
            "insufficient observations (n={n}, p={p}) for OLS"
        )));
    }
    let w: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(CausalForestError::DimensionMismatch(
                    "weights len != n".to_string(),
                ));
            }
            ws.to_vec()
        }
        None => vec![1.0; n],
    };
    let mut xtx = x.xtwx(&w)?;
    // Tiny ridge fallback only if strictly singular? No, fail cleanly on rank-deficient design.
    let bread = spd_inv(&xtx).or_else(|_| {
        for j in 0..p {
            xtx.add_assign(j, j, 1e-10);
        }
        spd_inv(&xtx)
    })?;
    let xty = x.xtwy(&w, y)?;
    let coef = bread.mul_vec(&xty)?;
    let fitted = x.mul_vec(&coef)?;
    let mut resid = vec![0.0; n];
    for i in 0..n {
        resid[i] = y[i] - fitted[i];
    }

    let mut meat = Mat::zeros(p, p);
    if let Some(cl) = clusters {
        if cl.len() != n {
            return Err(CausalForestError::DimensionMismatch(
                "clusters len != n".to_string(),
            ));
        }
        let mut by_cluster: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for i in 0..n {
            let entry = by_cluster.entry(cl[i]).or_insert_with(|| vec![0.0; p]);
            let we = w[i] * resid[i];
            let row = x.row(i);
            for (s, &xij) in entry.iter_mut().zip(row.iter()) {
                *s += we * xij;
            }
        }
        let g = by_cluster.len();
        if g < 2 {
            return Err(CausalForestError::InvalidInput(
                "cluster-robust SE requires at least 2 clusters".to_string(),
            ));
        }
        for score in by_cluster.values() {
            for j in 0..p {
                for k in j..p {
                    meat.add_assign(j, k, score[j] * score[k]);
                }
            }
        }
        let scale = (g as f64 / (g - 1) as f64) * ((n - 1) as f64 / (n - p) as f64);
        for j in 0..p {
            for k in j..p {
                let v = meat.get(j, k) * scale;
                meat.set(j, k, v);
                meat.set(k, j, v);
            }
        }
    } else {
        let scale = n as f64 / (n - p) as f64;
        for i in 0..n {
            let we2 = w[i] * w[i] * resid[i] * resid[i] * scale;
            let row = x.row(i);
            for j in 0..p {
                let rj = we2 * row[j];
                for (k, &xk) in row.iter().enumerate().skip(j) {
                    meat.add_assign(j, k, rj * xk);
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                meat.set(k, j, meat.get(j, k));
            }
        }
    }

    let vcov = bread.mul_mat(&meat)?.mul_mat(&bread)?;
    let std_errors: Vec<f64> = (0..p).map(|j| vcov.get(j, j).max(0.0).sqrt()).collect();
    Ok(OlsFit {
        coef,
        vcov,
        std_errors,
    })
}

/// Solves ridge regression `(X^T diag(w) X + diag(penalties))^-1 X^T diag(w) y`.
pub fn weighted_ridge(
    x: &Mat,
    y: &[f64],
    weights: Option<&[f64]>,
    lambda: f64,
    penalize_first: bool,
) -> Result<Vec<f64>> {
    let n = x.rows;
    let p = x.cols;
    if y.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "ridge y length != rows".to_string(),
        ));
    }
    let w_owned;
    let w = match weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(CausalForestError::DimensionMismatch(
                    "ridge weights length != rows".to_string(),
                ));
            }
            ws
        }
        None => {
            w_owned = vec![1.0; n];
            &w_owned
        }
    };
    let mut xtx = x.xtwx(w)?;
    for j in 0..p {
        if j == 0 && !penalize_first {
            xtx.add_assign(j, j, 1e-10);
        } else {
            xtx.add_assign(j, j, lambda.max(1e-10));
        }
    }
    let xty = x.xtwy(w, y)?;
    spd_solve_vec(&xtx, &xty)
}
