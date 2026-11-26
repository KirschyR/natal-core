//! CUDA source, NVRTC compilation, and typed launchers for the stencil kernels.

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

/// CUDA C implementing the two-pass stencil and its counter-based RNG.
const STENCIL_SOURCE: &str = r#"
#define ST_EPS 1e-10f
#define ST_PI 3.14159265358979323846f

__device__ __forceinline__ unsigned int st_mulhi(unsigned int a, unsigned int b) {
    return (unsigned int)(((unsigned long long)a * (unsigned long long)b) >> 32);
}

__device__ __forceinline__ void st_philox(
    unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3,
    unsigned int key0, unsigned int key1,
    unsigned int* o0, unsigned int* o1, unsigned int* o2, unsigned int* o3)
{
    const unsigned int M0 = 0xD2511F53u;
    const unsigned int M1 = 0xCD9E8D57u;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;
    for (int i = 0; i < 10; ++i) {
        unsigned int h0 = st_mulhi(M0, c0);
        unsigned int l0 = M0 * c0;
        unsigned int h1 = st_mulhi(M1, c2);
        unsigned int l1 = M1 * c2;
        unsigned int n0 = h1 ^ c1 ^ key0;
        unsigned int n1 = l1;
        unsigned int n2 = h0 ^ c3 ^ key1;
        unsigned int n3 = l0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        key0 += W0;
        key1 += W1;
    }
    *o0 = c0; *o1 = c1; *o2 = c2; *o3 = c3;
}

struct StRng {
    unsigned long long edge;
    unsigned long long draw;
    unsigned int key0;
    unsigned int key1;
    unsigned int buffer[4];
    int index;
};

__device__ __forceinline__ void st_rng_init(
    StRng* state, unsigned long long edge, unsigned int key0, unsigned int key1)
{
    state->edge = edge;
    state->draw = 0ULL;
    state->key0 = key0;
    state->key1 = key1;
    state->index = 4;
}

__device__ __forceinline__ unsigned int st_rng_next(StRng* state) {
    if (state->index >= 4) {
        unsigned int o0, o1, o2, o3;
        st_philox(
            (unsigned int)(state->edge & 0xFFFFFFFFu),
            (unsigned int)(state->edge >> 32),
            (unsigned int)(state->draw & 0xFFFFFFFFu),
            (unsigned int)(state->draw >> 32),
            state->key0, state->key1,
            &o0, &o1, &o2, &o3);
        state->buffer[0] = o0;
        state->buffer[1] = o1;
        state->buffer[2] = o2;
        state->buffer[3] = o3;
        state->draw += 1ULL;
        state->index = 0;
    }
    return state->buffer[state->index++];
}

__device__ __forceinline__ float st_uniform(StRng* state) {
    unsigned int bits = st_rng_next(state);
    return (float)(bits >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float st_normal(StRng* state) {
    float u1 = st_uniform(state);
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    float u2 = st_uniform(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * ST_PI * u2);
}

__device__ float st_gamma(StRng* state, float shape) {
    if (!isfinite(shape) || shape <= ST_EPS) {
        return 0.0f;
    }
    if (shape >= 2.028240960365167e31f) {
        return shape;
    }
    if (shape >= 1.0e8f) {
        float z = st_normal(state);
        return fmaxf(shape + sqrtf(shape) * z, 0.0f);
    }
    float boost = 1.0f;
    if (shape < 1.0f) {
        float u = st_uniform(state);
        if (u <= 0.0f) {
            u = 1e-7f;
        }
        boost = powf(u, 1.0f / shape);
        shape += 1.0f;
    }
    float d = shape - 1.0f / 3.0f;
    float c = 1.0f / sqrtf(9.0f * d);
    for (int iter = 0; iter < 10000; ++iter) {
        float x = st_normal(state);
        float v = 1.0f + c * x;
        if (v <= 0.0f) {
            continue;
        }
        v = v * v * v;
        float u = st_uniform(state);
        if (u < 1.0f - 0.0331f * x * x * x * x) {
            return d * v * boost;
        }
        if (logf(u) < 0.5f * x * x + d * (1.0f - v + logf(v))) {
            return d * v * boost;
        }
    }
    return 0.0f;
}

__device__ __forceinline__ float st_continuous_binomial(
    StRng* a, StRng* b, float value, float rate)
{
    if (!isfinite(value) || !isfinite(rate) || value <= 0.0f || rate <= 0.0f) {
        return 0.0f;
    }
    if (rate >= 1.0f) {
        return value;
    }
    if (value <= 1.0f + ST_EPS) {
        return value * rate;
    }
    float concentration = value - 1.0f;
    float alpha = fmaxf(rate * concentration, ST_EPS);
    float beta = fmaxf((1.0f - rate) * concentration, ST_EPS);
    float ga = st_gamma(a, alpha);
    float gb = st_gamma(b, beta);
    float denominator = ga + gb;
    float proportion = (denominator > ST_EPS) ? (ga / denominator) : rate;
    if (ga == 0.0f) {
        proportion = 0.0f;
    }
    return value * proportion;
}

extern "C" __global__ void stencil_prepare(
    const float* ind,
    const float* kernel,
    const float* z,
    float* out,
    float* obuf,
    float* sbuf,
    int rows,
    int cols,
    int n_planes,
    int k,
    float rate,
    unsigned long long tick,
    unsigned int keyA0,
    unsigned int keyA1,
    unsigned int keyB0,
    unsigned int keyB1,
    unsigned int keyG0,
    unsigned int keyG1)
{
    int n = rows * cols;
    int total = n_planes * n;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int plane = idx / n;
    int src = idx - plane * n;
    int r = src / cols;
    int c = src - r * cols;
    unsigned long long base =
        ((unsigned long long)tick * (unsigned long long)n_planes + (unsigned long long)plane)
        * (unsigned long long)n * (unsigned long long)n;

    StRng rng_a;
    StRng rng_b;
    st_rng_init(&rng_a, base + (unsigned long long)src, keyA0, keyA1);
    st_rng_init(&rng_b, base + (unsigned long long)src, keyB0, keyB1);
    float outbound = st_continuous_binomial(&rng_a, &rng_b, ind[idx], rate);

    float invz = (z[src] > 0.0f) ? (1.0f / z[src]) : 0.0f;
    float gamma_sum = 0.0f;
    int center = k / 2;
    for (int kr = 0; kr < k; ++kr) {
        for (int kc = 0; kc < k; ++kc) {
            if (kr == center && kc == center) {
                continue;
            }
            float weight = kernel[kr * k + kc];
            if (weight <= 0.0f) {
                continue;
            }
            int dr = kr - center;
            int dc = kc - center;
            int rr = r + dr;
            int cc = c + dc;
            if (rr < 0 || rr >= rows || cc < 0 || cc >= cols) {
                continue;
            }
            if (outbound <= 1.0f + ST_EPS) {
                continue;
            }
            float alpha = weight * invz * (outbound - 1.0f);
            if (alpha <= ST_EPS) {
                continue;
            }
            int dst = rr * cols + cc;
            StRng rng_g;
            st_rng_init(
                &rng_g,
                base + (unsigned long long)src * (unsigned long long)n
                    + (unsigned long long)dst,
                keyG0,
                keyG1);
            gamma_sum += st_gamma(&rng_g, alpha);
        }
    }

    out[idx] = ind[idx] - outbound;
    obuf[idx] = outbound;
    sbuf[idx] = gamma_sum;
}

extern "C" __global__ void stencil_gather(
    const float* ind,
    const float* kernel,
    const float* z,
    const float* obuf,
    const float* sbuf,
    float* out,
    int rows,
    int cols,
    int n_planes,
    int k,
    unsigned long long tick,
    unsigned int keyG0,
    unsigned int keyG1)
{
    int n = rows * cols;
    int total = n_planes * n;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int plane = idx / n;
    int dst = idx - plane * n;
    int r = dst / cols;
    int c = dst - r * cols;
    unsigned long long base =
        ((unsigned long long)tick * (unsigned long long)n_planes + (unsigned long long)plane)
        * (unsigned long long)n * (unsigned long long)n;

    float total_value = ind[idx] - obuf[idx];
    int center = k / 2;
    for (int kr = 0; kr < k; ++kr) {
        for (int kc = 0; kc < k; ++kc) {
            if (kr == center && kc == center) {
                continue;
            }
            float weight = kernel[kr * k + kc];
            if (weight <= 0.0f) {
                continue;
            }
            int dr = kr - center;
            int dc = kc - center;
            int sr = r - dr;
            int sc = c - dc;
            if (sr < 0 || sr >= rows || sc < 0 || sc >= cols) {
                continue;
            }
            int src = sr * cols + sc;
            int src_idx = plane * n + src;
            float invz = (z[src] > 0.0f) ? (1.0f / z[src]) : 0.0f;
            float normalized = weight * invz;
            float outbound = obuf[src_idx];
            float gamma_sum = sbuf[src_idx];
            if (outbound <= 1.0f + ST_EPS || gamma_sum <= ST_EPS) {
                total_value += outbound * normalized;
                continue;
            }
            float alpha = normalized * (outbound - 1.0f);
            float gamma = 0.0f;
            if (alpha > ST_EPS) {
                StRng rng_g;
                st_rng_init(
                    &rng_g,
                    base + (unsigned long long)src * (unsigned long long)n
                        + (unsigned long long)dst,
                    keyG0,
                    keyG1);
                gamma = st_gamma(&rng_g, alpha);
            }
            total_value += outbound * gamma / gamma_sum;
        }
    }
    out[idx] = total_value;
}
"#;

/// Compiled stencil kernels for one CUDA context.
pub struct StencilKernels {
    prepare: CudaFunction,
    gather: CudaFunction,
    total: usize,
}

impl StencilKernels {
    /// Compile and load the stencil kernels.
    pub fn load(
        context: &Arc<CudaContext>,
        rows: usize,
        cols: usize,
        n_planes: usize,
    ) -> Result<Self, String> {
        let total = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(n_planes))
            .ok_or_else(|| "rows*cols*n_planes overflows usize".to_owned())?;
        if total == 0 {
            return Err("empty stencil problem".to_owned());
        }
        let (major, minor) = context
            .compute_capability()
            .map_err(|err| format!("compute capability query failed: {err}"))?;
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(STENCIL_SOURCE, opts)
            .map_err(|err| format!("NVRTC compilation failed: {err}"))?;
        let module = context
            .load_module(ptx)
            .map_err(|err| format!("loading stencil module failed: {err}"))?;
        let prepare = module
            .load_function("stencil_prepare")
            .map_err(|err| format!("loading stencil_prepare failed: {err}"))?;
        let gather = module
            .load_function("stencil_gather")
            .map_err(|err| format!("loading stencil_gather failed: {err}"))?;
        Ok(Self {
            prepare,
            gather,
            total,
        })
    }

    /// Launch pass 1.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        stream: &Arc<CudaStream>,
        ind: &CudaSlice<f32>,
        kernel: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        obuf: &mut CudaSlice<f32>,
        sbuf: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        n_planes: usize,
        k: usize,
        rate: f32,
        tick: u64,
        keys: [u32; 6],
    ) -> Result<(), String> {
        let rows_i = rows as i32;
        let cols_i = cols as i32;
        let planes_i = n_planes as i32;
        let k_i = k as i32;
        let config = LaunchConfig::for_num_elems(self.total as u32);
        let mut launch = stream.launch_builder(&self.prepare);
        launch.arg(ind);
        launch.arg(kernel);
        launch.arg(z);
        launch.arg(&mut *out);
        launch.arg(&mut *obuf);
        launch.arg(&mut *sbuf);
        launch.arg(&rows_i);
        launch.arg(&cols_i);
        launch.arg(&planes_i);
        launch.arg(&k_i);
        launch.arg(&rate);
        launch.arg(&tick);
        launch.arg(&keys[0]);
        launch.arg(&keys[1]);
        launch.arg(&keys[2]);
        launch.arg(&keys[3]);
        launch.arg(&keys[4]);
        launch.arg(&keys[5]);
        unsafe { launch.launch(config) }
            .map(|_| ())
            .map_err(|err| format!("stencil_prepare launch failed: {err}"))
    }

    /// Launch pass 2.
    #[allow(clippy::too_many_arguments)]
    pub fn gather(
        &self,
        stream: &Arc<CudaStream>,
        ind: &CudaSlice<f32>,
        kernel: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        obuf: &CudaSlice<f32>,
        sbuf: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        n_planes: usize,
        k: usize,
        tick: u64,
        keys: [u32; 2],
    ) -> Result<(), String> {
        let rows_i = rows as i32;
        let cols_i = cols as i32;
        let planes_i = n_planes as i32;
        let k_i = k as i32;
        let config = LaunchConfig::for_num_elems(self.total as u32);
        let mut launch = stream.launch_builder(&self.gather);
        launch.arg(ind);
        launch.arg(kernel);
        launch.arg(z);
        launch.arg(obuf);
        launch.arg(sbuf);
        launch.arg(&mut *out);
        launch.arg(&rows_i);
        launch.arg(&cols_i);
        launch.arg(&planes_i);
        launch.arg(&k_i);
        launch.arg(&tick);
        launch.arg(&keys[0]);
        launch.arg(&keys[1]);
        unsafe { launch.launch(config) }
            .map(|_| ())
            .map_err(|err| format!("stencil_gather launch failed: {err}"))
    }
}
