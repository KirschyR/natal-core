//! CUDA source, NVRTC compilation, and typed launchers for the stencil kernels.

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

/// CUDA C implementing the two-pass stencil and its counter-based RNG.
const STENCIL_SOURCE: &str = include_str!("../../gpu_stencil_kernels.cu");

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
