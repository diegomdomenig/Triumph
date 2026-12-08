//! Minimal CMA-ES (Hansen's (mu/mu_w, lambda)-CMA-ES with rank-one and rank-mu
//! updates), maximising a noisy objective. Small dimensions only (full
//! covariance with a Jacobi eigendecomposition each generation).

use crate::rng::Rng;

pub struct Cmaes {
    pub n: usize,
    pub lambda: usize,
    mu: usize,
    w: Vec<f64>,
    mueff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    pub mean: Vec<f64>,
    pub sigma: f64,
    c: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    d: Vec<f64>,
    pc: Vec<f64>,
    ps: Vec<f64>,
    pub generation: usize,
}

impl Cmaes {
    pub fn new(mean: Vec<f64>, sigma: f64, lambda: Option<usize>) -> Cmaes {
        let n = mean.len();
        let nf = n as f64;
        let lambda = lambda.filter(|&l| l >= 4).unwrap_or(4 + (3.0 * nf.ln()).floor() as usize);
        let mu = lambda / 2;
        let mut w: Vec<f64> = (0..mu).map(|i| (mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).collect();
        let s: f64 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= s);
        let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
        let cc = (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf);
        let cs = (mueff + 2.0) / (nf + mueff + 5.0);
        let c1 = 2.0 / ((nf + 1.3).powi(2) + mueff);
        let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0).powi(2) + mueff));
        let damps = 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        let ident = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
        Cmaes {
            n,
            lambda,
            mu,
            w,
            mueff,
            cc,
            cs,
            c1,
            cmu,
            damps,
            chi_n,
            mean,
            sigma,
            c: (0..n).map(|i| (0..n).map(|j| ident(i, j)).collect()).collect(),
            b: (0..n).map(|i| (0..n).map(|j| ident(i, j)).collect()).collect(),
            d: vec![1.0; n],
            pc: vec![0.0; n],
            ps: vec![0.0; n],
            generation: 0,
        }
    }

    /// Sample a population.
    pub fn ask(&mut self, rng: &mut Rng) -> Vec<Vec<f64>> {
        (0..self.lambda)
            .map(|_| {
                let z: Vec<f64> = (0..self.n).map(|_| rng.normal()).collect();
                // y = B * D * z
                let dz: Vec<f64> = (0..self.n).map(|i| self.d[i] * z[i]).collect();
                (0..self.n)
                    .map(|i| self.mean[i] + self.sigma * (0..self.n).map(|j| self.b[i][j] * dz[j]).sum::<f64>())
                    .collect()
            })
            .collect()
    }

    /// Update with the fitness (higher is better) of the population returned by `ask`.
    pub fn tell(&mut self, xs: &[Vec<f64>], fitness: &[f64]) {
        let n = self.n;
        let mut order: Vec<usize> = (0..xs.len()).collect();
        order.sort_by(|&a, &b| fitness[b].partial_cmp(&fitness[a]).unwrap_or(std::cmp::Ordering::Equal));
        let old = self.mean.clone();
        let ys: Vec<Vec<f64>> = order[..self.mu]
            .iter()
            .map(|&k| (0..n).map(|i| (xs[k][i] - old[i]) / self.sigma).collect())
            .collect();
        let yw: Vec<f64> = (0..n).map(|i| (0..self.mu).map(|k| self.w[k] * ys[k][i]).sum()).collect();
        for i in 0..n {
            self.mean[i] = old[i] + self.sigma * yw[i];
        }
        // C^{-1/2} yw = B D^{-1} B^T yw
        let bt_yw: Vec<f64> = (0..n).map(|j| (0..n).map(|i| self.b[i][j] * yw[i]).sum::<f64>() / self.d[j]).collect();
        let cinv_yw: Vec<f64> = (0..n).map(|i| (0..n).map(|j| self.b[i][j] * bt_yw[j]).sum()).collect();
        let k_s = (self.cs * (2.0 - self.cs) * self.mueff).sqrt();
        for i in 0..n {
            self.ps[i] = (1.0 - self.cs) * self.ps[i] + k_s * cinv_yw[i];
        }
        let ps_norm = self.ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        let g = (self.generation + 1) as f64;
        let hsig = ps_norm / (1.0 - (1.0 - self.cs).powf(2.0 * g)).sqrt() / self.chi_n < 1.4 + 2.0 / (n as f64 + 1.0);
        let hs = if hsig { 1.0 } else { 0.0 };
        let k_c = (self.cc * (2.0 - self.cc) * self.mueff).sqrt();
        for i in 0..n {
            self.pc[i] = (1.0 - self.cc) * self.pc[i] + hs * k_c * yw[i];
        }
        let dh = (1.0 - hs) * self.cc * (2.0 - self.cc);
        for i in 0..n {
            for j in 0..n {
                let rank_mu: f64 = (0..self.mu).map(|k| self.w[k] * ys[k][i] * ys[k][j]).sum();
                self.c[i][j] = (1.0 - self.c1 - self.cmu) * self.c[i][j]
                    + self.c1 * (self.pc[i] * self.pc[j] + dh * self.c[i][j])
                    + self.cmu * rank_mu;
            }
        }
        self.sigma *= ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).exp();
        let (vals, vecs) = jacobi_eigen(&self.c);
        self.d = vals.iter().map(|v| v.max(1e-20).sqrt()).collect();
        self.b = vecs;
        self.generation += 1;
    }
}

/// Eigendecomposition of a symmetric matrix by cyclic Jacobi rotations.
/// Returns (eigenvalues, eigenvectors as columns of the matrix).
pub fn jacobi_eigen(m: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = m.len();
    let mut a: Vec<Vec<f64>> = m.to_vec();
    // symmetrise
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = v;
            a[j][i] = v;
        }
    }
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _sweep in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i][j] * a[i][j]).sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_reconstructs() {
        let m = vec![vec![4.0, 1.0, 0.5], vec![1.0, 3.0, 0.2], vec![0.5, 0.2, 1.0]];
        let (vals, vecs) = jacobi_eigen(&m);
        for i in 0..3 {
            for j in 0..3 {
                let r: f64 = (0..3).map(|k| vecs[i][k] * vals[k] * vecs[j][k]).sum();
                assert!((r - m[i][j]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn optimises_quadratic() {
        // maximise -(x - target)^2 with an ill-conditioned scaling
        let target = [1.0, -2.0, 3.0, 0.5, -1.0];
        let scale = [1.0, 10.0, 0.1, 3.0, 1.0];
        let mut es = Cmaes::new(vec![0.0; 5], 1.0, None);
        let mut rng = Rng::new(5);
        for _ in 0..400 {
            let xs = es.ask(&mut rng);
            let f: Vec<f64> = xs
                .iter()
                .map(|x| -(0..5).map(|i| (scale[i] * (x[i] - target[i])).powi(2)).sum::<f64>())
                .collect();
            es.tell(&xs, &f);
        }
        for i in 0..5 {
            assert!((es.mean[i] - target[i]).abs() < 1e-3, "{:?}", es.mean);
        }
    }
}
