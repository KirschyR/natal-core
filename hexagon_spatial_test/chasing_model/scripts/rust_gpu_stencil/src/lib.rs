//! Standalone CUDA direct-stencil migration prototype.
//!
//! This crate has no dependency on natal.  It exposes a small C ABI so the
//! Python demo can load the same shared library with `ctypes` under any Python
//! interpreter that has NumPy.

mod kernels;
mod plan;
mod rng;

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use kernels::StencilKernels;
use plan::{source_normalizers, validate};
use rng::{role_key, ROLE_GAMMA, ROLE_OUTBOUND_A, ROLE_OUTBOUND_B};

thread_local! {
    static LAST_ERROR: RefCell<CString> =
        RefCell::new(CString::new("").expect("empty CString"));
}

fn clear_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new("").expect("empty CString");
    });
}

fn set_error(message: impl Into<String>) {
    let message = message.into().replace('\0', " ");
    let value = CString::new(message).unwrap_or_else(|_| CString::new("").unwrap());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = value;
    });
}

fn ffi_call<F: FnOnce() -> Result<(), String>>(body: F) -> i32 {
    clear_error();
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => 0,
        Ok(Err(message)) => {
            set_error(message);
            -1
        }
        Err(_) => {
            set_error("panic inside gpu_stencil_rs");
            -2
        }
    }
}

struct Migrator {
    _context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: StencilKernels,
    rows: usize,
    cols: usize,
    n_planes: usize,
    n: usize,
    k: usize,
    kernel: CudaSlice<f32>,
    z: CudaSlice<f32>,
    ind: CudaSlice<f32>,
    out: CudaSlice<f32>,
    obuf: CudaSlice<f32>,
    sbuf: CudaSlice<f32>,
}

impl Migrator {
    fn new(
        rows: usize,
        cols: usize,
        n_planes: usize,
        kernel: &[f32],
        k: usize,
    ) -> Result<Self, String> {
        validate(rows, cols, n_planes, kernel, k)?;
        let n = rows * cols;
        let total = n_planes * n;
        if total > u32::MAX as usize {
            return Err("n_planes*rows*cols exceeds the launch limit".to_owned());
        }
        let context =
            CudaContext::new(0).map_err(|err| format!("could not create CUDA context: {err}"))?;
        let stream = context.default_stream();
        let kernels = StencilKernels::load(&context, rows, cols, n_planes)?;
        let z_host = source_normalizers(rows, cols, kernel, k);
        let kernel_device = stream
            .clone_htod(kernel)
            .map_err(|err| format!("kernel upload failed: {err}"))?;
        let z_device = stream
            .clone_htod(&z_host)
            .map_err(|err| format!("Z upload failed: {err}"))?;
        let ind = stream
            .alloc_zeros::<f32>(total)
            .map_err(|err| format!("input allocation failed: {err}"))?;
        let out = stream
            .alloc_zeros::<f32>(total)
            .map_err(|err| format!("output allocation failed: {err}"))?;
        let obuf = stream
            .alloc_zeros::<f32>(total)
            .map_err(|err| format!("outbound allocation failed: {err}"))?;
        let sbuf = stream
            .alloc_zeros::<f32>(total)
            .map_err(|err| format!("gamma-sum allocation failed: {err}"))?;
        Ok(Self {
            _context: context,
            stream,
            kernels,
            rows,
            cols,
            n_planes,
            n,
            k,
            kernel: kernel_device,
            z: z_device,
            ind,
            out,
            obuf,
            sbuf,
        })
    }

    fn total(&self) -> usize {
        self.n_planes * self.n
    }

    fn upload(&mut self, fields: &[f32]) -> Result<(), String> {
        if fields.len() != self.total() {
            return Err(format!(
                "upload length {} does not match expected {}",
                fields.len(),
                self.total()
            ));
        }
        if fields.iter().any(|value| !value.is_finite()) {
            return Err("upload contains non-finite values".to_owned());
        }
        self.ind = self
            .stream
            .clone_htod(fields)
            .map_err(|err| format!("input upload failed: {err}"))?;
        Ok(())
    }

    fn run(&mut self, rate: f32, seed: u64, tick: u64) -> Result<(), String> {
        if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
            return Err("rate must be finite and in [0, 1]".to_owned());
        }
        let (a0, a1) = role_key(seed, ROLE_OUTBOUND_A);
        let (b0, b1) = role_key(seed, ROLE_OUTBOUND_B);
        let (g0, g1) = role_key(seed, ROLE_GAMMA);
        self.kernels.prepare(
            &self.stream,
            &self.ind,
            &self.kernel,
            &self.z,
            &mut self.out,
            &mut self.obuf,
            &mut self.sbuf,
            self.rows,
            self.cols,
            self.n_planes,
            self.k,
            rate,
            tick,
            [a0, a1, b0, b1, g0, g1],
        )?;
        self.kernels.gather(
            &self.stream,
            &self.ind,
            &self.kernel,
            &self.z,
            &self.obuf,
            &self.sbuf,
            &mut self.out,
            self.rows,
            self.cols,
            self.n_planes,
            self.k,
            tick,
            [g0, g1],
        )?;
        self.stream
            .synchronize()
            .map_err(|err| format!("stream synchronize failed: {err}"))
    }

    fn download(&self, out: &mut [f32]) -> Result<(), String> {
        if out.len() != self.total() {
            return Err(format!(
                "download length {} does not match expected {}",
                out.len(),
                self.total()
            ));
        }
        let host = self
            .stream
            .clone_dtoh(&self.out)
            .map_err(|err| format!("output download failed: {err}"))?;
        out.copy_from_slice(&host);
        Ok(())
    }
}

/// Write the last error string into `buffer`.
///
/// Returns the number of bytes needed, including the trailing NUL.  The caller
/// may pass a null buffer to query the size.
///
/// # Safety
/// `buffer` must be null or point to at least `len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_last_error(buffer: *mut c_char, len: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let value = slot.borrow();
        let bytes = value.as_bytes_with_nul();
        if !buffer.is_null() && len > 0 {
            let copy_len = bytes.len().min(len);
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast(), copy_len);
            if copy_len == len {
                *buffer.add(len - 1) = 0;
            }
        }
        bytes.len()
    })
}

/// Create a migrator and write its opaque handle to `out_handle`.
///
/// # Safety
/// `kernel_ptr` must point to `kernel_len` readable `f32` values and
/// `out_handle` must point to a writable pointer slot.  The returned handle
/// must be released with [`gpu_stencil_destroy`].
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_create(
    rows: u32,
    cols: u32,
    n_planes: u32,
    kernel_ptr: *const f32,
    kernel_len: usize,
    k: u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    ffi_call(|| {
        if out_handle.is_null() {
            return Err("out_handle is null".to_owned());
        }
        if kernel_ptr.is_null() {
            return Err("kernel_ptr is null".to_owned());
        }
        let kk = k as usize;
        if kernel_len != kk * kk {
            return Err("kernel_len must equal k*k".to_owned());
        }
        let kernel = unsafe { std::slice::from_raw_parts(kernel_ptr, kernel_len) };
        let migrator = Migrator::new(rows as usize, cols as usize, n_planes as usize, kernel, kk)?;
        let raw = Box::into_raw(Box::new(migrator));
        unsafe {
            *out_handle = raw.cast::<c_void>();
        }
        Ok(())
    })
}

/// Upload `fields` (C-contiguous f32, length n_planes*rows*cols).
///
/// # Safety
/// `handle` must be a live handle from [`gpu_stencil_create`] and `fields` must
/// point to the declared number of readable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_upload(handle: *mut c_void, fields: *const f32) -> i32 {
    ffi_call(|| {
        if handle.is_null() {
            return Err("handle is null".to_owned());
        }
        if fields.is_null() {
            return Err("fields is null".to_owned());
        }
        let migrator = unsafe { &mut *handle.cast::<Migrator>() };
        let values = unsafe { std::slice::from_raw_parts(fields, migrator.total()) };
        migrator.upload(values)
    })
}

/// Run one migration tick on the uploaded fields.
///
/// # Safety
/// `handle` must be a live handle from [`gpu_stencil_create`].
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_run(
    handle: *mut c_void,
    rate: f32,
    seed: u64,
    tick: u64,
) -> i32 {
    ffi_call(|| {
        if handle.is_null() {
            return Err("handle is null".to_owned());
        }
        let migrator = unsafe { &mut *handle.cast::<Migrator>() };
        migrator.run(rate, seed, tick)
    })
}

/// Download the last migration result into `out`.
///
/// # Safety
/// `handle` must be a live handle from [`gpu_stencil_create`] and `out` must
/// point to the declared number of writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_download(handle: *mut c_void, out: *mut f32) -> i32 {
    ffi_call(|| {
        if handle.is_null() {
            return Err("handle is null".to_owned());
        }
        if out.is_null() {
            return Err("out is null".to_owned());
        }
        let migrator = unsafe { &mut *handle.cast::<Migrator>() };
        let values = unsafe { std::slice::from_raw_parts_mut(out, migrator.total()) };
        migrator.download(values)
    })
}

/// Destroy a migrator handle.  Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a handle returned by [`gpu_stencil_create`] that has
/// not already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn gpu_stencil_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle.cast::<Migrator>()));
        }
    }
}
