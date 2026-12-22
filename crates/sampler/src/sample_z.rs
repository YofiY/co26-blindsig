//! Discrete Gaussians over the integers with any centre and width.

use crate::Rng;

/// A sample of D_{Z,s,c}: x with probability proportional to exp(−π (x − c)² / s²).
///
/// This is Karney's Algorithm D ("Sampling exactly from the normal distribution", ACM TOMS
/// 2016, Section 7), which rejects from a geometric envelope and needs no table, so one routine
/// serves every width of the schemes: about 3.4 for the gadget cosets up to several thousands
/// for the perturbations, with real centres.
///
/// Karney's algorithm is exact when its Bernoulli trials are. Here they compare a uniform
/// 53-bit value with an exponential computed in `f64`, so each acceptance probability carries
/// a relative error of about 2^-53. (The authors' C implementation runs the same algorithm
/// with 16-bit uniform values.)
pub fn sample_z(rng: &mut impl Rng, centre: f64, s: f64) -> i64 {
    assert!(s > 0.0 && s.is_finite() && centre.is_finite());
    let sigma = s / (2.0 * std::f64::consts::PI).sqrt();
    let width = sigma.ceil() as u64;
    // exp(−1/2), the parameter of the geometric envelope.
    let inv_sqrt_e = (-0.5f64).exp();
    loop {
        // D1: k ≥ 0 with probability (1 − e^{−1/2}) e^{−k/2}.
        let mut k = 0u32;
        while rng.uniform_f64() < inv_sqrt_e {
            k += 1;
        }
        // D2: keep k with probability e^{−k(k−1)/2}, so that k has weight e^{−k²/2}.
        if k >= 2 && rng.uniform_f64() >= (-0.5 * (k as f64) * (k as f64 - 1.0)).exp() {
            continue;
        }
        // D3: a sign.
        let sign = if rng.bit() { 1.0 } else { -1.0 };
        // D4–D6: an integer i0 + j with (i0 + j − sign·c)/σ = k + x, x in [0, 1).
        let di0 = sigma * k as f64 + sign * centre;
        let i0 = di0.ceil();
        let x0 = (i0 - di0) / sigma;
        let j = rng.below(width) as f64;
        let x = x0 + j / sigma;
        if x >= 1.0 {
            continue;
        }
        // D7: zero is reached from both signs; keep one of them.
        if k == 0 && x == 0.0 && sign < 0.0 {
            continue;
        }
        // D8: the rest of the Gaussian weight, e^{−x(2k+x)/2}.
        if rng.uniform_f64() >= (-0.5 * x * (2.0 * k as f64 + x)).exp() {
            continue;
        }
        return (sign * (i0 + j)) as i64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;
    use std::collections::HashMap;

    /// Pearson's χ² of `count` samples against the exact distribution, with the values of
    /// expected count below 10 pooled, and the number of degrees of freedom.
    fn chi_squared(centre: f64, s: f64, count: usize, seed: &[u8]) -> (f64, usize, f64, f64) {
        let mut rng = Xof::new(seed, b"sample_z");
        let mut hist: HashMap<i64, u64> = HashMap::new();
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for _ in 0..count {
            let x = sample_z(&mut rng, centre, s);
            *hist.entry(x).or_default() += 1;
            sum += x as f64;
            sum_sq += (x as f64 - centre).powi(2);
        }
        let sigma = s / (2.0 * std::f64::consts::PI).sqrt();
        let reach = (12.0 * sigma).ceil() as i64 + 2;
        let c0 = centre.round() as i64;
        let support: Vec<i64> = (c0 - reach..=c0 + reach).collect();
        let weights: Vec<f64> = support
            .iter()
            .map(|&x| (-std::f64::consts::PI * (x as f64 - centre).powi(2) / (s * s)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        assert!(
            hist.keys().all(|x| support.contains(x)),
            "a sample 12σ away"
        );
        let (mut chi, mut bins) = (0.0, 0usize);
        let (mut pooled_exp, mut pooled_obs) = (0.0, 0.0);
        for (x, w) in support.iter().zip(&weights) {
            let expected = w / total * count as f64;
            let observed = *hist.get(x).unwrap_or(&0) as f64;
            if expected < 10.0 {
                pooled_exp += expected;
                pooled_obs += observed;
            } else {
                chi += (observed - expected).powi(2) / expected;
                bins += 1;
            }
        }
        if pooled_exp >= 10.0 {
            chi += (pooled_obs - pooled_exp).powi(2) / pooled_exp;
            bins += 1;
        }
        (chi, bins - 1, sum / count as f64, sum_sq / count as f64)
    }

    #[test]
    fn matches_the_discrete_gaussian() {
        // The widths of Table C.4: s_L/b_L and s_H/b_H of the gadget cosets, the perturbation
        // widths sqrt(s_2² − s_L²) and sqrt(s_4² − s_H²), s_4, and s_1, with centres in every
        // position relative to the integers; then widths below the smoothing parameter.
        let cases = [
            (0.0, 3.387_189),
            (0.5, 3.387_189),
            (-0.25, 3.387_189),
            (12.0 / 13.0, 3.387_189),
            (62.0 / 63.0, 3.387_189),
            (0.3, 3.42),
            (-7.25, 62.555),
            (1234.567, 76.499),
            (-0.01, 4781.463),
            (0.0, 1.0),
            (0.5, 1.0),
            (0.4, 0.8),
            (1e6 + 0.75, 2.5),
        ];
        for (i, &(centre, s)) in cases.iter().enumerate() {
            let count = 400_000;
            let (chi, dof, mean, second) = chi_squared(centre, s, count, &[i as u8]);
            // A χ² variable with `dof` degrees of freedom has mean dof and variance 2·dof; five
            // standard deviations above the mean has probability below 10^-5.
            let limit = dof as f64 + 5.0 * (2.0 * dof as f64).sqrt();
            assert!(dof >= 1);
            assert!(
                chi < limit,
                "centre {centre}, s {s}: χ² = {chi:.1} with {dof} degrees of freedom"
            );
            let sigma = s / (2.0 * std::f64::consts::PI).sqrt();
            let tol = 5.0 * sigma / (count as f64).sqrt();
            if s >= 3.0 {
                // Above the smoothing parameter the mean is c and the variance σ².
                assert!(
                    (mean - centre).abs() < tol,
                    "mean {mean} for centre {centre}"
                );
                assert!((second / (sigma * sigma) - 1.0).abs() < 0.02);
            }
        }
    }

    /// A sampler that kept both signs of zero, or dropped it, fails this.
    #[test]
    fn zero_has_its_weight() {
        let mut rng = Xof::new(b"zero", b"");
        let s = 2.0f64;
        let count = 200_000;
        let zeros = (0..count)
            .filter(|_| sample_z(&mut rng, 0.0, s) == 0)
            .count();
        let total: f64 = (-40..=40)
            .map(|x| (-std::f64::consts::PI * (x * x) as f64 / (s * s)).exp())
            .sum();
        let p = 1.0 / total;
        let sd = (p * (1.0 - p) * count as f64).sqrt();
        assert!((zeros as f64 - p * count as f64).abs() < 5.0 * sd);
    }
}
