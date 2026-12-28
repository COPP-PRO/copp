//! Process and dynamic-library lifecycle helpers for safe parallel workers
//! and clean host unloading across platforms.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(any(
    target_os = "windows",
    target_os = "macos",
    target_os = "freebsd",
    all(
        target_os = "linux",
        any(
            target_env = "gnu",
            all(target_env = "musl", not(target_feature = "crt-static"))
        ),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use std::sync::atomic::AtomicBool;

/// Pin the current executable or shared library (`DLL` / `.dylib` / `.so`) in
/// memory before spawning threads that may outlive the host's `FreeLibrary`
/// or `dlclose` call.
#[cfg(target_os = "windows")]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    use core::ffi::c_void;

    static PINNED: AtomicBool = AtomicBool::new(false);
    if PINNED.load(Ordering::Acquire) {
        return true;
    }

    const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const c_void,
            ph_module: *mut *mut c_void,
        ) -> i32;
    }

    let addr = (pin_current_module as *const ()).cast::<c_void>();
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: `addr` points to code inside this module and `module` is a valid out-pointer;
    // `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS` tells Windows to treat `lp_module_name` as an address.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            addr,
            &mut module,
        )
    };
    if ok != 0 && !module.is_null() {
        PINNED.store(true, Ordering::Release);
        true
    } else {
        false
    }
}

#[cfg(target_os = "macos")]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    use core::ffi::{c_char, c_int, c_void};

    static PINNED: AtomicBool = AtomicBool::new(false);
    if PINNED.load(Ordering::Acquire) {
        return true;
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    const RTLD_LAZY: c_int = 0x1;
    const RTLD_NOLOAD: c_int = 0x10;
    const RTLD_NODELETE: c_int = 0x80;

    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    }

    let addr = (pin_current_module as *const ()).cast::<c_void>();
    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `addr` resides in the active Mach-O image and `info` is valid writable storage.
    let resolved = unsafe { dladdr(addr, &mut info) };
    if resolved != 0 && !info.dli_fname.is_null() {
        // SAFETY: `info.dli_fname` is a valid NUL-terminated path returned by `dladdr`;
        // `RTLD_NOLOAD | RTLD_NODELETE` pins the already-loaded image permanently in memory.
        let handle = unsafe { dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE) };
        if !handle.is_null() {
            PINNED.store(true, Ordering::Release);
            return true;
        }
    }
    false
}

#[cfg(all(
    target_os = "linux",
    target_env = "musl",
    target_feature = "crt-static",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    // A statically linked musl executable cannot be dynamically unloaded.
    true
}

#[cfg(all(
    target_os = "linux",
    any(
        target_env = "gnu",
        all(target_env = "musl", not(target_feature = "crt-static"))
    ),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    use core::ffi::{c_char, c_int, c_void};

    static PINNED: AtomicBool = AtomicBool::new(false);
    if PINNED.load(Ordering::Acquire) {
        return true;
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct Elf64Phdr {
        p_type: u32,
        p_flags: u32,
        p_offset: u64,
        p_vaddr: u64,
        p_paddr: u64,
        p_filesz: u64,
        p_memsz: u64,
        p_align: u64,
    }

    #[repr(C)]
    struct DlPhdrInfo {
        dlpi_addr: usize,
        dlpi_name: *const c_char,
        dlpi_phdr: *const Elf64Phdr,
        dlpi_phnum: u16,
    }

    const RTLD_LAZY: c_int = 0x00001;
    const RTLD_NOLOAD: c_int = 0x00004;
    const RTLD_NODELETE: c_int = 0x01000;
    const PT_LOAD: u32 = 1;

    #[cfg_attr(target_env = "gnu", link(name = "dl"))]
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    }

    unsafe extern "C" {
        fn dl_iterate_phdr(
            callback: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int,
            data: *mut c_void,
        ) -> c_int;
    }

    struct ProbeCtx {
        target_addr: usize,
        in_main_exe: bool,
    }

    unsafe extern "C" fn check_main_exe(
        info: *mut DlPhdrInfo,
        _size: usize,
        data: *mut c_void,
    ) -> c_int {
        if info.is_null() || data.is_null() {
            return 0;
        }
        // SAFETY: `dl_iterate_phdr` passes a valid `DlPhdrInfo` pointer and our `ProbeCtx` pointer.
        let (phdr_info, ctx) = unsafe { (&*info, &mut *data.cast::<ProbeCtx>()) };
        // On glibc, the main executable entry has an empty string in `dlpi_name`.
        // SAFETY: `dlpi_name` is NUL-terminated when non-null.
        let is_main = !phdr_info.dlpi_name.is_null() && unsafe { *phdr_info.dlpi_name } == 0;
        if !is_main || phdr_info.dlpi_phdr.is_null() {
            return 0;
        }
        let phnum = usize::from(phdr_info.dlpi_phnum);
        for idx in 0..phnum {
            // SAFETY: `idx < dlpi_phnum` stays within the program header table for this image.
            let phdr = unsafe { &*phdr_info.dlpi_phdr.add(idx) };
            if phdr.p_type != PT_LOAD {
                continue;
            }
            let start = phdr_info.dlpi_addr.wrapping_add(phdr.p_vaddr as usize);
            let end = start.saturating_add(phdr.p_memsz as usize);
            if ctx.target_addr >= start && ctx.target_addr < end {
                ctx.in_main_exe = true;
                return 1;
            }
        }
        0
    }

    let addr = (pin_current_module as *const ()).cast::<c_void>();
    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `addr` lies in the loaded image and `info` is writable stack storage.
    let resolved = unsafe { dladdr(addr, &mut info) };
    if resolved != 0 && !info.dli_fname.is_null() {
        // SAFETY: `info.dli_fname` is a valid path from `dladdr`; `RTLD_NOLOAD | RTLD_NODELETE`
        // pins shared libraries without loading new objects.
        let handle = unsafe { dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE) };
        if !handle.is_null() {
            PINNED.store(true, Ordering::Release);
            return true;
        }
    }

    // Fallback for `DF_1_PIE` main executables where `dlopen(main_exe, RTLD_NOLOAD)` returns NULL
    // because the main executable is never unloaded anyway.
    let mut ctx = ProbeCtx {
        target_addr: addr.addr(),
        in_main_exe: false,
    };
    // SAFETY: `check_main_exe` only inspects read-only phdrs and updates `ctx` synchronously.
    unsafe {
        dl_iterate_phdr(check_main_exe, (&raw mut ctx).cast::<c_void>());
    }
    if ctx.in_main_exe {
        PINNED.store(true, Ordering::Release);
        return true;
    }
    false
}

#[cfg(target_os = "freebsd")]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    use core::ffi::{c_char, c_int, c_void};

    static PINNED: AtomicBool = AtomicBool::new(false);
    if PINNED.load(Ordering::Acquire) {
        return true;
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct ElfPhdr {
        p_type: u32,
        p_flags: u32,
        p_offset: usize,
        p_vaddr: usize,
        p_paddr: usize,
        p_filesz: usize,
        p_memsz: usize,
        p_align: usize,
    }

    #[repr(C)]
    struct DlPhdrInfo {
        dlpi_addr: usize,
        dlpi_name: *const c_char,
        dlpi_phdr: *const ElfPhdr,
        dlpi_phnum: u16,
    }

    const RTLD_LAZY: c_int = 1;
    const RTLD_NODELETE: c_int = 0x1000;
    const RTLD_NOLOAD: c_int = 0x2000;
    const PT_LOAD: u32 = 1;

    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dl_iterate_phdr(
            callback: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int,
            data: *mut c_void,
        ) -> c_int;
    }

    struct ProbeCtx {
        target_addr: usize,
        is_first: bool,
        in_main_exe: bool,
    }

    unsafe extern "C" fn check_main_exe(
        info: *mut DlPhdrInfo,
        _size: usize,
        data: *mut c_void,
    ) -> c_int {
        if info.is_null() || data.is_null() {
            return 0;
        }
        // SAFETY: `dl_iterate_phdr` passes a valid `DlPhdrInfo` and our `ProbeCtx`.
        let (phdr_info, ctx) = unsafe { (&*info, &mut *data.cast::<ProbeCtx>()) };
        let was_first = ctx.is_first;
        ctx.is_first = false;
        let is_main = was_first
            || (!phdr_info.dlpi_name.is_null() && unsafe { *phdr_info.dlpi_name } == 0);
        if !is_main || phdr_info.dlpi_phdr.is_null() {
            return 0;
        }
        let phnum = usize::from(phdr_info.dlpi_phnum);
        for idx in 0..phnum {
            // SAFETY: `idx < dlpi_phnum` stays within the program header table.
            let phdr = unsafe { &*phdr_info.dlpi_phdr.add(idx) };
            if phdr.p_type != PT_LOAD {
                continue;
            }
            let start = phdr_info.dlpi_addr.wrapping_add(phdr.p_vaddr);
            let end = start.saturating_add(phdr.p_memsz);
            if ctx.target_addr >= start && ctx.target_addr < end {
                ctx.in_main_exe = true;
                return 1;
            }
        }
        0
    }

    let addr = (pin_current_module as *const ()).cast::<c_void>();
    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `addr` resides in the active ELF image and `info` is writable stack storage.
    let resolved = unsafe { dladdr(addr, &mut info) };
    if resolved != 0 && !info.dli_fname.is_null() {
        // SAFETY: `info.dli_fname` is a NUL-terminated path returned by `dladdr`.
        let handle = unsafe { dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE) };
        if !handle.is_null() {
            PINNED.store(true, Ordering::Release);
            return true;
        }
    }

    let mut ctx = ProbeCtx {
        target_addr: addr.addr(),
        is_first: true,
        in_main_exe: false,
    };
    // SAFETY: `check_main_exe` inspects read-only phdrs and updates `ctx` synchronously.
    unsafe {
        dl_iterate_phdr(check_main_exe, (&raw mut ctx).cast::<c_void>());
    }
    if ctx.in_main_exe {
        PINNED.store(true, Ordering::Release);
        return true;
    }
    false
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "macos",
    target_os = "freebsd",
    all(
        target_os = "linux",
        any(target_env = "gnu", target_env = "musl"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
#[inline(never)]
pub(crate) fn pin_current_module() -> bool {
    false
}

static WORKER_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
static POOL_OWNER_PID: AtomicU32 = AtomicU32::new(0);

#[inline]
fn worker_pool(work_items: usize, threshold: usize) -> Option<&'static rayon::ThreadPool> {
    if work_items < threshold || !pin_current_module() {
        return None;
    }
    let pid = std::process::id();
    let owner = POOL_OWNER_PID.load(Ordering::Acquire);
    if owner == 0 {
        match POOL_OWNER_PID.compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {}
            Err(existing) if existing == pid => {}
            Err(_) => return None,
        }
    } else if owner != pid {
        return None;
    }
    let pool = WORKER_POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().build().ok());
    let pool = pool.as_ref()?;
    // Re-check `std::process::id()` after initialization in case `fork()` raced.
    if std::process::id() != pid {
        return None;
    }
    Some(pool)
}

/// Run `parallel` inside a dedicated process-local Rayon pool when `work_items >= threshold`,
/// the host module can be pinned against unload, pool creation succeeds without panicking, and
/// the current process matches the pool's creator PID (avoiding deadlocks after `fork()`).
/// Otherwise executes `sequential` cleanly on the caller thread.
pub(crate) fn run_parallel_if_safe<Ctx, F, G, R>(
    ctx: Ctx,
    work_items: usize,
    threshold: usize,
    sequential: F,
    parallel: G,
) -> R
where
    F: FnOnce(Ctx) -> R,
    G: FnOnce(Ctx) -> R + Send,
    Ctx: Send,
    R: Send,
{
    if let Some(pool) = worker_pool(work_items, threshold) {
        pool.install(move || parallel(ctx))
    } else {
        sequential(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::{pin_current_module, run_parallel_if_safe};

    #[cfg(any(
        target_os = "windows",
        target_os = "macos",
        target_os = "freebsd",
        all(
            target_os = "linux",
            any(target_env = "gnu", target_env = "musl"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    #[test]
    fn pin_current_module_succeeds() {
        assert!(pin_current_module());
        assert!(pin_current_module());
    }

    #[test]
    fn run_parallel_if_safe_covers_sequential_and_parallel() {
        let seq = run_parallel_if_safe(vec![1_i32, 2, 3], 3, 10, |v| v.iter().sum::<i32>(), |v| v.iter().sum::<i32>());
        assert_eq!(seq, 6);

        let par = run_parallel_if_safe(
            vec![1_i32, 2, 3, 4],
            16,
            8,
            |_| -1,
            |v| v.iter().sum::<i32>(),
        );
        assert_eq!(par, 10);
    }
}
