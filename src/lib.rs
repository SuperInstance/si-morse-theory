//! Morse theory for agent state landscapes.
//!
//! Morse theory connects the topology of a manifold to the critical points
//! of a smooth function on it. For agent fleets:
//!
//! - The "landscape" is the space of possible fleet configurations
//! - The "function" is a cost/utility (e.g., conservation violation)
//! - Critical points = configurations where the fleet is locally optimal
//! - The Morse index (number of descending directions) tells us stability:
//!   - Index 0 = stable minimum (fleet equilibrium)
//!   - Index k = saddle point (k ways to destabilize)
//!   - Index n = unstable maximum
//!
//! Key theorem: M_k - M_{k-1} + ... ± M_0 = β_k (Morse inequalities)
//! where M_k = number of critical points of index k, β_k = Betti number.

/// A critical point of the fleet cost function.
#[derive(Debug, Clone)]
pub struct CriticalPoint {
    pub position: Vec<f64>,
    pub value: f64,
    pub index: usize,        // Morse index = # negative eigenvalues of Hessian
    pub stability: Stability,
}

/// Stability classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stability {
    Stable,       // Index 0: local minimum
    Saddle,       // Index 1..n-1: saddle point
    Unstable,     // Index n: local maximum
}

impl CriticalPoint {
    pub fn new(position: Vec<f64>, value: f64, index: usize) -> Self {
        let stability = if index == 0 { Stability::Stable }
                       else if index >= position.len() && position.len() > 0 { Stability::Unstable }
                       else { Stability::Saddle };
        Self { position, value, index, stability }
    }
    pub fn dim(&self) -> usize { self.position.len() }
}

/// A Morse function (smooth scalar field on agent state space).
pub trait MorseFunction: std::fmt::Debug + Clone {
    /// Evaluate f(x).
    fn evaluate(&self, x: &[f64]) -> f64;
    /// Gradient ∇f(x).
    fn gradient(&self, x: &[f64]) -> Vec<f64>;
    /// Hessian ∂²f/∂xᵢ∂xⱼ (flattened upper triangle).
    fn hessian(&self, x: &[f64]) -> Vec<Vec<f64>>;

    /// Count Morse index = number of negative eigenvalues of Hessian.
    fn morse_index(&self, x: &[f64]) -> usize {
        let h = self.hessian(x);
        let n = h.len();
        if n == 0 { return 0; }
        // Count sign changes in pivots of Gaussian elimination
        let mut a = h.clone();
        let mut neg_count = 0;
        for i in 0..n {
            // Find pivot
            let mut max_row = i;
            for k in (i+1)..n {
                if a[k][i].abs() > a[max_row][i].abs() { max_row = k; }
            }
            if a[max_row][i].abs() < 1e-12 { continue; }
            if max_row != i { let tmp = a[i].clone(); a[i] = a[max_row].clone(); a[max_row] = tmp; }
            if a[i][i] < 0.0 { neg_count += 1; }
            for k in (i+1)..n {
                let factor = a[k][i] / a[i][i];
                for j in i..n { a[k][j] -= factor * a[i][j]; }
            }
        }
        neg_count
    }

    /// Find critical points via gradient descent from multiple starting points.
    fn find_critical_points(&self, starts: &[Vec<f64>], lr: f64, max_iter: usize) -> Vec<CriticalPoint> {
        let mut critical = vec![];
        for start in starts {
            let mut x = start.clone();
            for _ in 0..max_iter {
                let grad = self.gradient(&x);
                let norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
                if norm < 1e-8 { break; }
                for i in 0..x.len() { x[i] -= lr * grad[i]; }
            }
            let grad = self.gradient(&x);
            let norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if norm < 1e-6 {
                let idx = self.morse_index(&x);
                let val = self.evaluate(&x);
                // Check if we already found a nearby critical point
                let is_new = !critical.iter().any(|cp: &CriticalPoint| {
                    cp.position.iter().zip(x.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() < 0.1
                });
                if is_new {
                    critical.push(CriticalPoint::new(x.clone(), val, idx));
                }
            }
        }
        critical
    }
}

/// Quadratic Morse function: f(x) = Σ aᵢ(xᵢ - cᵢ)²
/// Hessian = diag(2aᵢ), so index = count of negative aᵢ.
#[derive(Debug, Clone)]
pub struct QuadraticMorse {
    pub coefficients: Vec<f64>,
    pub centers: Vec<f64>,
}

impl QuadraticMorse {
    pub fn new(coefficients: Vec<f64>, centers: Vec<f64>) -> Self {
        Self { coefficients, centers }
    }
    pub fn pure_well(dim: usize) -> Self {
        Self { coefficients: vec![1.0; dim], centers: vec![0.0; dim] }
    }
    pub fn saddle(dim: usize, saddle_dims: usize) -> Self {
        let mut coeffs = vec![1.0; dim];
        for i in 0..saddle_dims.min(dim) { coeffs[i] = -1.0; }
        Self { coefficients: coeffs, centers: vec![0.0; dim] }
    }
}

impl MorseFunction for QuadraticMorse {
    fn evaluate(&self, x: &[f64]) -> f64 {
        self.coefficients.iter().zip(x.iter()).zip(self.centers.iter())
            .map(|((a, xi), ci)| a * (xi - ci).powi(2)).sum()
    }
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        self.coefficients.iter().zip(x.iter()).zip(self.centers.iter())
            .map(|((a, xi), ci)| 2.0 * a * (xi - ci)).collect()
    }
    fn hessian(&self, _x: &[f64]) -> Vec<Vec<f64>> {
        let n = self.coefficients.len();
        let mut h = vec![vec![0.0; n]; n];
        for i in 0..n { h[i][i] = 2.0 * self.coefficients[i]; }
        h
    }
}

/// Double-well potential: f(x) = (x²-1)² in each dimension.
#[derive(Debug, Clone)]
pub struct DoubleWellMorse { pub dim: usize }

impl DoubleWellMorse {
    pub fn new(dim: usize) -> Self { Self { dim } }
}

impl MorseFunction for DoubleWellMorse {
    fn evaluate(&self, x: &[f64]) -> f64 {
        x.iter().map(|xi| (xi.powi(2) - 1.0).powi(2)).sum()
    }
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|xi| 4.0 * xi * (xi.powi(2) - 1.0)).collect()
    }
    fn hessian(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let n = self.dim;
        let mut h = vec![vec![0.0; n]; n];
        for i in 0..n { h[i][i] = 4.0 * (3.0 * x[i].powi(2) - 1.0); }
        h
    }
}

/// Morse inequalities: M_k ≥ β_k, and M_k - M_{k-1} + ... ± M_0 ≥ β_k - β_{k-1} + ... ± β_0
pub fn check_morse_inequalities(critical_counts: &[usize], betti: &[usize]) -> MorseInequalityCheck {
    let mut weak_holds = true;
    let mut strong_holds = true;
    let n = critical_counts.len().max(betti.len());
    let mut m = vec![0usize; n]; let mut b = vec![0usize; n];
    for i in 0..critical_counts.len() { m[i] = critical_counts[i]; }
    for i in 0..betti.len() { b[i] = betti[i]; }

    for k in 0..n {
        // Weak: M_k ≥ β_k
        if m[k] < b[k] { weak_holds = false; }
        // Strong: alternating sum
        let mut alt_m = 0isize; let mut alt_b = 0isize;
        for i in 0..=k {
            let sign = if (k - i) % 2 == 0 { 1isize } else { -1isize };
            alt_m += sign * m[i] as isize;
            alt_b += sign * b[i] as isize;
        }
        if alt_m < alt_b { strong_holds = false; }
    }
    MorseInequalityCheck { weak_holds, strong_holds, critical_counts: m, betti_numbers: b }
}

/// Result of Morse inequality check.
#[derive(Debug, Clone)]
pub struct MorseInequalityCheck {
    pub weak_holds: bool,
    pub strong_holds: bool,
    pub critical_counts: Vec<usize>,
    pub betti_numbers: Vec<usize>,
}

/// Euler characteristic from critical points: χ = Σ(-1)^index · M_index
pub fn euler_from_critical(points: &[CriticalPoint]) -> i64 {
    points.iter().map(|p| {
        if p.index % 2 == 0 { 1i64 } else { -1i64 }
    }).sum()
}

/// Morse complex: critical points connected by gradient flow lines.
#[derive(Debug, Clone)]
pub struct MorseComplex {
    pub critical_points: Vec<CriticalPoint>,
    pub connections: Vec<(usize, usize)>, // (source_index, target_index)
}

impl MorseComplex {
    pub fn from_critical_points(points: Vec<CriticalPoint>) -> Self {
        let mut connections = vec![];
        // Connect critical points that differ by exactly 1 in index
        for i in 0..points.len() {
            for j in 0..points.len() {
                if i != j && points[j].index == points[i].index + 1 {
                    // Check proximity
                    let dist: f64 = points[i].position.iter().zip(points[j].position.iter())
                        .map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
                    if dist < 10.0 { connections.push((i, j)); }
                }
            }
        }
        Self { critical_points: points, connections }
    }
    pub fn n_stable(&self) -> usize { self.critical_points.iter().filter(|p| p.stability == Stability::Stable).count() }
    pub fn n_unstable(&self) -> usize { self.critical_points.iter().filter(|p| p.stability == Stability::Unstable).count() }
    pub fn n_saddle(&self) -> usize { self.critical_points.iter().filter(|p| p.stability == Stability::Saddle).count() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quadratic_well_evaluate() {
        let f = QuadraticMorse::pure_well(2);
        assert!((f.evaluate(&[0.0, 0.0]) - 0.0).abs() < 1e-10);
        assert!((f.evaluate(&[1.0, 0.0]) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_gradient() {
        let f = QuadraticMorse::pure_well(2);
        let g = f.gradient(&[1.0, 2.0]);
        assert!((g[0] - 2.0).abs() < 1e-10);
        assert!((g[1] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_hessian() {
        let f = QuadraticMorse::pure_well(2);
        let h = f.hessian(&[0.0, 0.0]);
        assert!((h[0][0] - 2.0).abs() < 1e-10);
        assert!((h[1][1] - 2.0).abs() < 1e-10);
        assert!(h[0][1].abs() < 1e-10);
    }

    #[test]
    fn test_well_index_zero() {
        let f = QuadraticMorse::pure_well(2);
        let idx = f.morse_index(&[0.0, 0.0]);
        assert_eq!(idx, 0, "Minimum should have index 0");
    }

    #[test]
    fn test_saddle_index() {
        let f = QuadraticMorse::saddle(2, 1); // 1 negative direction
        let idx = f.morse_index(&[0.0, 0.0]);
        assert_eq!(idx, 1, "Saddle should have index 1");
    }

    #[test]
    fn test_maximum_index() {
        let f = QuadraticMorse::new(vec![-1.0, -1.0], vec![0.0, 0.0]);
        let idx = f.morse_index(&[0.0, 0.0]);
        assert_eq!(idx, 2, "Maximum should have index 2");
    }

    #[test]
    fn test_find_critical_well() {
        let f = QuadraticMorse::pure_well(2);
        let starts = vec![vec![2.0, 3.0], vec![-1.0, 1.0]];
        let critical = f.find_critical_points(&starts, 0.1, 1000);
        assert!(!critical.is_empty(), "Should find the minimum");
        let min = critical.iter().find(|cp| cp.index == 0);
        assert!(min.is_some(), "Should find index-0 critical point");
    }

    #[test]
    fn test_critical_point_stability() {
        let stable = CriticalPoint::new(vec![0.0, 0.0], 0.0, 0);
        assert_eq!(stable.stability, Stability::Stable);
        let saddle = CriticalPoint::new(vec![0.0, 0.0], 0.0, 1);
        assert_eq!(saddle.stability, Stability::Saddle);
    }

    #[test]
    fn test_double_well_two_minima() {
        let f = DoubleWellMorse::new(1);
        let starts = vec![vec![-2.0], vec![2.0], vec![0.0]];
        let critical = f.find_critical_points(&starts, 0.01, 2000);
        let minima: Vec<_> = critical.iter().filter(|cp| cp.index == 0).collect();
        let saddles: Vec<_> = critical.iter().filter(|cp| cp.index > 0).collect();
        assert!(minima.len() >= 2, "Double well should have 2 minima, found {}", minima.len());
        assert!(saddles.len() >= 1, "Double well should have 1 saddle");
    }

    #[test]
    fn test_double_well_evaluate() {
        let f = DoubleWellMorse::new(1);
        assert!((f.evaluate(&[1.0]) - 0.0).abs() < 1e-10, "x=1 is minimum");
        assert!((f.evaluate(&[-1.0]) - 0.0).abs() < 1e-10, "x=-1 is minimum");
        assert!((f.evaluate(&[0.0]) - 1.0).abs() < 1e-10, "x=0 is saddle");
    }

    #[test]
    fn test_morse_inequalities_trivial() {
        // One minimum, no other critical points → M₀=1, β₀=1
        let check = check_morse_inequalities(&[1], &[1]);
        assert!(check.weak_holds);
        assert!(check.strong_holds);
    }

    #[test]
    fn test_morse_inequalities_sphere() {
        // S² has min(1), saddle(1), max(1) → M₀=1, M₁=1, M₂=1
        // Betti: β₀=1, β₁=0, β₂=1
        let check = check_morse_inequalities(&[1, 1, 1], &[1, 0, 1]);
        assert!(check.weak_holds, "M₀=1≥β₀=1, M₁=1≥β₁=0, M₂=1≥β₂=1");
    }

    #[test]
    fn test_euler_from_critical() {
        let points = vec![
            CriticalPoint::new(vec![0.0], 0.0, 0),
            CriticalPoint::new(vec![1.0], 0.0, 1),
            CriticalPoint::new(vec![2.0], 0.0, 2),
        ];
        let chi = euler_from_critical(&points);
        assert_eq!(chi, 1); // 1 - 1 + 1 = 1 (index 0→+1, 1→-1, 2→+1)
    }

    #[test]
    fn test_morse_complex() {
        let points = vec![
            CriticalPoint::new(vec![0.0, 0.0], 0.0, 0),
            CriticalPoint::new(vec![0.5, 0.5], 0.5, 1),
        ];
        let complex = MorseComplex::from_critical_points(points);
        assert_eq!(complex.n_stable(), 1);
        assert_eq!(complex.n_saddle(), 1);
    }

    #[test]
    fn test_quadratic_custom_centers() {
        let f = QuadraticMorse::new(vec![1.0, 1.0], vec![3.0, 4.0]);
        assert!((f.evaluate(&[3.0, 4.0]) - 0.0).abs() < 1e-10);
        let g = f.gradient(&[3.0, 4.0]);
        assert!(g[0].abs() < 1e-10);
        assert!(g[1].abs() < 1e-10);
    }

    #[test]
    fn test_double_well_gradient() {
        let f = DoubleWellMorse::new(1);
        let g = f.gradient(&[1.0]);
        assert!(g[0].abs() < 1e-10, "Gradient at minimum should be 0");
        let g0 = f.gradient(&[0.0]);
        assert!(g0[0].abs() < 1e-10, "Gradient at saddle should be 0");
    }

    #[test]
    fn test_euler_sphere() {
        // Sphere: 1 min + 1 saddle + 1 max = 1 - 1 + 1 = 1 (= χ(S²))
        let points = vec![
            CriticalPoint::new(vec![0.0], 0.0, 0),
            CriticalPoint::new(vec![0.5], 0.0, 1),
            CriticalPoint::new(vec![1.0], 0.0, 2),
        ];
        assert_eq!(euler_from_critical(&points), 1);
    }
}
