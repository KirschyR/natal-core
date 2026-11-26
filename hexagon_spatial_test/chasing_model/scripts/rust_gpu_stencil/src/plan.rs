//! Host-side stencil plan: geometry validation, offsets, and `Z_s`.

/// Validate grid, plane count, and kernel shape.
pub fn validate(
    rows: usize,
    cols: usize,
    n_planes: usize,
    kernel: &[f32],
    k: usize,
) -> Result<(), String> {
    if rows == 0 || cols == 0 || n_planes == 0 {
        return Err("rows, cols, and n_planes must be positive".to_owned());
    }
    if k == 0 || k.is_multiple_of(2) {
        return Err("kernel size must be a positive odd number".to_owned());
    }
    if kernel.len() != k * k {
        return Err(format!(
            "kernel length {} does not match k*k = {}",
            kernel.len(),
            k * k
        ));
    }
    if kernel
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("kernel weights must be finite and nonnegative".to_owned());
    }
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| "rows*cols overflows usize".to_owned())?;
    n_planes
        .checked_mul(n)
        .ok_or_else(|| "n_planes*rows*cols overflows usize".to_owned())?;
    if (n as u64).checked_mul(n as u64).is_none() {
        return Err("rows*cols squared overflows u64".to_owned());
    }
    Ok(())
}

/// Return the positive off-centre kernel offsets in row-major order.
pub fn offsets(kernel: &[f32], k: usize) -> Vec<(i32, i32, f32)> {
    let center = (k / 2) as i32;
    let mut result = Vec::new();
    for kr in 0..k {
        for kc in 0..k {
            if kr == k / 2 && kc == k / 2 {
                continue;
            }
            let weight = kernel[kr * k + kc];
            if weight > 0.0 {
                result.push((kr as i32 - center, kc as i32 - center, weight));
            }
        }
    }
    result
}

/// Compute `Z_s` for every source deme, matching the Python/torch prototype.
pub fn source_normalizers(rows: usize, cols: usize, kernel: &[f32], k: usize) -> Vec<f32> {
    let n = rows * cols;
    let mut z = vec![0.0f32; n];
    for (dr, dc, weight) in offsets(kernel, k) {
        let r0 = (-dr).max(0) as usize;
        let r1 = (rows as i32 - dr).min(rows as i32) as usize;
        let c0 = (-dc).max(0) as usize;
        let c1 = (cols as i32 - dc).min(cols as i32) as usize;
        if r0 >= r1 || c0 >= c1 {
            continue;
        }
        for r in r0..r1 {
            let row = r * cols;
            for c in c0..c1 {
                z[row + c] += weight;
            }
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_even_kernel() {
        assert!(validate(3, 3, 1, &[1.0; 4], 2).is_err());
    }

    #[test]
    fn normalizer_matches_manual_sum() {
        let rows = 4;
        let cols = 5;
        let k = 3;
        let kernel = vec![0.1, 0.2, 0.3, 0.4, 9.0, 0.5, 0.6, 0.7, 0.8];
        let z = source_normalizers(rows, cols, &kernel, k);
        for r in 0..rows {
            for c in 0..cols {
                let mut want = 0.0f32;
                for dr in -1i32..=1 {
                    for dc in -1i32..=1 {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let rr = r as i32 + dr;
                        let cc = c as i32 + dc;
                        if rr >= 0 && rr < rows as i32 && cc >= 0 && cc < cols as i32 {
                            want += kernel[((dr + 1) * 3 + (dc + 1)) as usize];
                        }
                    }
                }
                assert!((z[r * cols + c] - want).abs() < 1e-6);
            }
        }
    }
}
