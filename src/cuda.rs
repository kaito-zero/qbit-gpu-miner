//! Minimal CUDA Driver API binding: nvcuda.dll is loaded at run time, so the
//! miner links against nothing and still runs on machines without CUDA.
#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::ptr;

pub type CUresult = c_int;
type CUdevice = c_int;
pub type CUdeviceptr = u64;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;

const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_CLOCK_RATE: c_int = 13;

#[cfg(windows)]
mod sys {
    use std::os::raw::{c_char, c_void};
    extern "system" {
        pub fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
}

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_char, c_int, c_void};
    extern "C" {
        fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, sym: *const c_char) -> *mut c_void;
    }
    pub unsafe fn LoadLibraryA(name: *const c_char) -> *mut c_void {
        dlopen(name, 2) // RTLD_NOW
    }
    pub unsafe fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void {
        dlsym(module, name)
    }
}

macro_rules! api {
    ($($field:ident : fn($($an:ident : $at:ty),* $(,)?) -> $ret:ty = $sym:literal;)*) => {
        pub struct Api { $(pub $field: unsafe extern "system" fn($($at),*) -> $ret,)* }
        impl Api {
            unsafe fn load(h: *mut c_void) -> Result<Api, String> {
                $(
                    let name = CString::new($sym).unwrap();
                    let p = sys::GetProcAddress(h, name.as_ptr());
                    if p.is_null() { return Err(format!("nvcuda.dll has no {}", $sym)); }
                    let $field: unsafe extern "system" fn($($at),*) -> $ret = std::mem::transmute(p);
                )*
                Ok(Api { $($field,)* })
            }
        }
    };
}

api! {
    cuInit: fn(flags: c_uint) -> CUresult = "cuInit";
    cuDeviceGetCount: fn(c: *mut c_int) -> CUresult = "cuDeviceGetCount";
    cuDeviceGet: fn(d: *mut CUdevice, o: c_int) -> CUresult = "cuDeviceGet";
    cuDeviceGetName: fn(n: *mut c_char, l: c_int, d: CUdevice) -> CUresult = "cuDeviceGetName";
    cuDeviceGetAttribute: fn(v: *mut c_int, a: c_int, d: CUdevice) -> CUresult = "cuDeviceGetAttribute";
    cuCtxCreate: fn(c: *mut CUcontext, f: c_uint, d: CUdevice) -> CUresult = "cuCtxCreate_v2";
    cuModuleLoadData: fn(m: *mut CUmodule, img: *const c_void) -> CUresult = "cuModuleLoadData";
    cuModuleGetFunction: fn(f: *mut CUfunction, m: CUmodule, n: *const c_char) -> CUresult = "cuModuleGetFunction";
    cuMemAlloc: fn(p: *mut CUdeviceptr, n: usize) -> CUresult = "cuMemAlloc_v2";
    cuMemFree: fn(p: CUdeviceptr) -> CUresult = "cuMemFree_v2";
    cuMemcpyHtoD: fn(d: CUdeviceptr, s: *const c_void, n: usize) -> CUresult = "cuMemcpyHtoD_v2";
    cuMemcpyDtoH: fn(d: *mut c_void, s: CUdeviceptr, n: usize) -> CUresult = "cuMemcpyDtoH_v2";
    cuMemsetD8: fn(d: CUdeviceptr, v: u8, n: usize) -> CUresult = "cuMemsetD8_v2";
    cuLaunchKernel: fn(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint,
                       bz: c_uint, shmem: c_uint, s: CUstream, params: *mut *mut c_void,
                       extra: *mut *mut c_void) -> CUresult = "cuLaunchKernel";
    cuCtxSynchronize: fn() -> CUresult = "cuCtxSynchronize";
    cuCtxSetCurrent: fn(c: CUcontext) -> CUresult = "cuCtxSetCurrent";
}

/// The CUDA context is created on, and only ever used from, the single GPU
/// worker thread, so handing the whole struct to that thread is sound.
unsafe impl Send for Gpu {}

pub struct Gpu {
    api: Api,
    pub name: String,
    pub sm_count: u32,
    pub clock_khz: u32,
    func: CUfunction,
    d_state: CUdeviceptr,
    d_out: CUdeviceptr,
    _ctx: CUcontext,
    _module: CUmodule,
}

fn chk(r: CUresult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with CUDA error {r}"))
    }
}

pub const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/qbit.ptx"));

impl Gpu {
    pub fn open(device: c_int) -> Result<Gpu, String> {
        if PTX.is_empty() {
            return Err("built without a GPU kernel (nvcc was unavailable)".into());
        }
        unsafe {
            let lib = CString::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }).unwrap();
            let h = sys::LoadLibraryA(lib.as_ptr());
            if h.is_null() {
                return Err("could not load the CUDA driver (no NVIDIA driver?)".into());
            }
            let api = Api::load(h)?;
            chk((api.cuInit)(0), "cuInit")?;
            let mut count: c_int = 0;
            chk((api.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            if count <= device {
                return Err(format!("CUDA device {device} not present ({count} found)"));
            }
            let mut dev: CUdevice = 0;
            chk((api.cuDeviceGet)(&mut dev, device), "cuDeviceGet")?;
            let mut buf = [0i8; 128];
            chk((api.cuDeviceGetName)(buf.as_mut_ptr() as *mut c_char, 128, dev), "cuDeviceGetName")?;
            let name = buf
                .iter()
                .take_while(|c| **c != 0)
                .map(|c| *c as u8 as char)
                .collect::<String>();
            let mut sm: c_int = 0;
            let mut clk: c_int = 0;
            chk((api.cuDeviceGetAttribute)(&mut sm, ATTR_MULTIPROCESSOR_COUNT, dev), "attr(sm)")?;
            let _ = (api.cuDeviceGetAttribute)(&mut clk, ATTR_CLOCK_RATE, dev);

            let mut ctx: CUcontext = ptr::null_mut();
            chk((api.cuCtxCreate)(&mut ctx, 0, dev), "cuCtxCreate")?;

            let image = CString::new(PTX).map_err(|e| e.to_string())?;
            let mut module: CUmodule = ptr::null_mut();
            chk((api.cuModuleLoadData)(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let fname = CString::new("qbit_search").unwrap();
            let mut func: CUfunction = ptr::null_mut();
            chk((api.cuModuleGetFunction)(&mut func, module, fname.as_ptr()), "cuModuleGetFunction")?;

            let mut d_state: CUdeviceptr = 0;
            let mut d_out: CUdeviceptr = 0;
            chk((api.cuMemAlloc)(&mut d_state, 25 * 8), "cuMemAlloc(state)")?;
            chk((api.cuMemAlloc)(&mut d_out, 2 * 8), "cuMemAlloc(out)")?;

            Ok(Gpu {
                api,
                name,
                sm_count: sm as u32,
                clock_khz: clk as u32,
                func,
                d_state,
                d_out,
                _ctx: ctx,
                _module: module,
            })
        }
    }

    /// A CUDA context is current per thread. The worker thread must bind it
    /// before touching any memory or launching anything.
    pub fn bind(&self) -> Result<(), String> {
        unsafe { chk((self.api.cuCtxSetCurrent)(self._ctx), "cuCtxSetCurrent") }
    }

    pub fn upload_state(&self, st: &[u64; 25]) -> Result<(), String> {
        unsafe {
            chk(
                (self.api.cuMemcpyHtoD)(self.d_state, st.as_ptr() as *const c_void, 25 * 8),
                "cuMemcpyHtoD(state)",
            )
        }
    }

    /// Search `blocks * threads * iters` nonces starting at `base`.
    pub fn search(
        &self,
        target: &[u64; 4],
        lane: u32,
        shift: u32,
        base: u64,
        blocks: u32,
        threads: u32,
        iters: u32,
    ) -> Result<Option<u64>, String> {
        unsafe {
            chk((self.api.cuMemsetD8)(self.d_out, 0, 16), "cuMemsetD8(out)")?;

            let mut p_state = self.d_state;
            let mut t0 = target[0];
            let mut t1 = target[1];
            let mut t2 = target[2];
            let mut t3 = target[3];
            let mut p_lane = lane;
            let mut p_shift = shift;
            let mut p_base = base;
            let mut p_iters = iters;
            let mut p_out = self.d_out;

            let mut params: [*mut c_void; 10] = [
                &mut p_state as *mut _ as *mut c_void,
                &mut t0 as *mut _ as *mut c_void,
                &mut t1 as *mut _ as *mut c_void,
                &mut t2 as *mut _ as *mut c_void,
                &mut t3 as *mut _ as *mut c_void,
                &mut p_lane as *mut _ as *mut c_void,
                &mut p_shift as *mut _ as *mut c_void,
                &mut p_base as *mut _ as *mut c_void,
                &mut p_iters as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
            ];

            chk(
                (self.api.cuLaunchKernel)(
                    self.func,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )?;
            chk((self.api.cuCtxSynchronize)(), "cuCtxSynchronize")?;

            let mut out = [0u64; 2];
            chk(
                (self.api.cuMemcpyDtoH)(out.as_mut_ptr() as *mut c_void, self.d_out, 16),
                "cuMemcpyDtoH(out)",
            )?;
            Ok(if out[0] != 0 { Some(out[1]) } else { None })
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuMemFree)(self.d_state);
            let _ = (self.api.cuMemFree)(self.d_out);
        }
    }
}
