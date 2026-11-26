//! Host-side role keys and a Philox reference for tests.
//!
//! The CUDA source in [`crate::kernels`] carries the device implementation.
//! This module mirrors the Python/torch prototype's key derivation so the two
//! backends can be compared on the same seed.

/// Domain-separation tag for the Beta numerator Gamma draw.
pub const ROLE_OUTBOUND_A: u32 = 11;
/// Domain-separation tag for the Beta denominator Gamma draw.
pub const ROLE_OUTBOUND_B: u32 = 12;
/// Domain-separation tag for the destination-allocation Gamma draw.
pub const ROLE_GAMMA: u32 = 21;

const MASK64: u64 = u64::MAX;
const SPLITMIX_ADD: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
const ROLE_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Return one SplitMix64 output for `value`.
pub fn splitmix64(value: u64) -> u64 {
    let mut mixed = value.wrapping_add(SPLITMIX_ADD);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(SPLITMIX_MUL1);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(SPLITMIX_MUL2);
    mixed ^ (mixed >> 31)
}

/// Derive the two 32-bit Philox key words for `(seed, role)`.
pub fn role_key(seed: u64, role: u32) -> (u32, u32) {
    let mixed = splitmix64((seed & MASK64) ^ (u64::from(role).wrapping_mul(ROLE_MIX)));
    (mixed as u32, (mixed >> 32) as u32)
}

/// Host Philox4x32-10 reference, used by host-only unit tests.
#[cfg(test)]
pub fn philox4x32_10(
    mut c0: u32,
    mut c1: u32,
    mut c2: u32,
    mut c3: u32,
    mut key0: u32,
    mut key1: u32,
) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..10 {
        let h0 = ((u64::from(M0) * u64::from(c0)) >> 32) as u32;
        let l0 = M0.wrapping_mul(c0);
        let h1 = ((u64::from(M1) * u64::from(c2)) >> 32) as u32;
        let l1 = M1.wrapping_mul(c2);
        let n0 = h1 ^ c1 ^ key0;
        let n1 = l1;
        let n2 = h0 ^ c3 ^ key1;
        let n3 = l0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        key0 = key0.wrapping_add(W0);
        key1 = key1.wrapping_add(W1);
    }
    [c0, c1, c2, c3]
}

/// Convert a 32-bit word to the 24-bit uniform used by the CUDA kernels.
#[cfg(test)]
pub fn uniform_from_u32(bits: u32) -> f32 {
    ((bits >> 8) as f32) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_is_stable() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(1), 0x910A_2DEC_8902_5CC1);
    }

    #[test]
    fn role_keys_differ_and_are_deterministic() {
        let a = role_key(42, ROLE_GAMMA);
        let b = role_key(42, ROLE_GAMMA);
        let c = role_key(42, ROLE_OUTBOUND_A);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn uniform_uses_24_bits() {
        assert_eq!(uniform_from_u32(1 << 8), 1.0 / 16_777_216.0);
        assert_eq!(uniform_from_u32(u32::MAX), 1.0 - 1.0 / 16_777_216.0);
    }

    #[test]
    fn philox_reference_is_reproducible() {
        let first = philox4x32_10(1, 2, 3, 4, 5, 6);
        let second = philox4x32_10(1, 2, 3, 4, 5, 6);
        assert_eq!(first, second);
        assert_eq!(first, [0xC0C8_39BC, 0x889C_87C5, 0x6198_6739, 0x2D46_23D0]);
    }
}
