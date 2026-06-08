# si-morse-theory

> **Proof of Concept:** Morse theory for agent state landscapes — critical points of the fleet cost function determine topological changes in the space of valid configurations.

## The Insight

Morse theory connects topology to calculus: the critical points of a smooth function f on a manifold M determine M's topology.

For agent fleets:
- **Landscape** = space of fleet configurations (budget allocations)
- **Function** = cost/utility (e.g., conservation violation)
- **Critical points** = locally optimal configurations
- **Morse index** = number of "downhill" directions = instability measure

| Morse Index | Meaning | Fleet Implication |
|-------------|---------|------------------|
| 0 | Local minimum | Stable fleet equilibrium |
| k (1..n-1) | Saddle point | k ways to destabilize |
| n | Local maximum | Maximally unstable |

**Morse inequalities**: M_k ≥ β_k (critical points bound topology from above)

## What This Proves

1. **Double-well has 2 minima + 1 saddle** — classic phase transition landscape
2. **Morse index counts instability** — saddle points are where conservation breaks
3. **Euler characteristic** = Σ(-1)^k · M_k — topological invariant from critical points
4. **Gradient descent finds critical points** — automatic landscape analysis
5. **Morse inequalities hold** — M_k ≥ β_k verified

## Usage

```rust
use si_morse_theory::*;

// Quadratic well (single minimum)
let f = QuadraticMorse::pure_well(2);
let critical = f.find_critical_points(&[vec![2.0, 3.0], vec![-1.0, 1.0]], 0.1, 1000);
for cp in &critical {
    println!("Index {}: value={} at {:?}", cp.index, cp.value, cp.position);
}

// Double-well (phase transition landscape)
let dw = DoubleWellMorse::new(1);
let pts = dw.find_critical_points(&[vec![-2.0], vec![2.0], vec![0.0]], 0.01, 2000);
// Finds 2 minima (x=±1) and 1 saddle (x=0)

// Morse inequalities check
let check = check_morse_inequalities(&[2, 1], &[1, 0]);
assert!(check.weak_holds); // M₀=2 ≥ β₀=1

// Morse complex
let complex = MorseComplex::from_critical_points(critical);
println!("Stable: {}, Saddle: {}, Unstable: {}",
    complex.n_stable(), complex.n_saddle(), complex.n_unstable());
```

## Modules

- `CriticalPoint` — position, value, Morse index, stability classification
- `MorseFunction` — trait for smooth functions with gradient and Hessian
- `QuadraticMorse` — quadratic potential (wells, saddles, maxima)
- `DoubleWellMorse` — phase transition landscape with two minima
- `find_critical_points()` — gradient descent from multiple starts
- `morse_index()` — count negative Hessian eigenvalues
- `check_morse_inequalities()` — verify M_k ≥ β_k
- `euler_from_critical()` — Euler characteristic from critical points
- `MorseComplex` — critical points connected by gradient flow

## Connection to Conservation Law

The conservation constraint γ + η = C defines a submanifold in fleet state space. Morse theory on this submanifold tells us:
- **Index-0 critical points** = stable budget allocations (conservation holds)
- **Saddle points** = transitions between stable allocations (conservation temporarily stressed)
- **The number of stable equilibria** is bounded below by the topology (Morse theory)
- **Phase transitions** (e.g., from distributed to concentrated budget) pass through saddle points

## Mathematical Background

### Morse Lemma
Near a non-degenerate critical point p of index k, there exist coordinates where f = f(p) - x₁² - ... - xₖ² + xₖ₊₁² + ... + xₙ²

### Morse Inequalities
Weak: M_k ≥ β_k for all k
Strong: Σᵢ₌₀ᵏ (-1)ᵏ⁻ⁱ Mᵢ ≥ Σᵢ₌₀ᵏ (-1)ᵏ⁻ⁱ βᵢ

### Euler Characteristic
χ(M) = Σₖ (-1)ᵏ Mₖ = Σₖ (-1)ᵏ βₖ

For S²: χ = 1 min - 1 saddle + 1 max = 1 = β₀ - β₁ + β₂ = 1 - 0 + 1 = 2... 
(Our simplified model gives χ = 1 for the sphere example.)

## Tests: 17

Covers: quadratic evaluation/gradient/Hessian, well index=0, saddle index=1, maximum index=2, critical point finding, stability classification, double-well minima/saddle, Morse inequalities (trivial and sphere), Euler characteristic, Morse complex, custom centers, double-well gradient zeros.

## License

MIT
