//! Gerätepuffer mit Freigabe beim Verlassen und einfache Hin-/Rückkopie (für Prüfungen und Zustand).
use ikarus_l0::{CmdList, Device, DevicePtr};
use std::ffi::c_void;

/// `view`: Ausschnitt eines anderen Puffers, der länger lebt; gibt nichts frei.
pub struct Buf<'a> { d: &'a Device, view: bool, pub p: DevicePtr, pub(crate) vm: Option<Box<ikarus_l0::prefix::Prefix<'a>>> }
impl<'a> Buf<'a> {
    pub(crate) fn prefix(d: &'a Device, capacity: usize, size: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let mut vm = Box::new(ikarus_l0::prefix::Prefix::new(d, capacity)?);
        vm.extend(size)?;
        Ok(Self { d, view: false, p: DevicePtr { ptr: vm.ptr(), size }, vm: Some(vm) })
    }
    /// Wie `prefix`, aber in Stücken zu `part` Bytes, damit `shrink` das Ende wieder freigeben kann.
    pub(crate) fn parts(d: &'a Device, size: usize, part: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let vm = Box::new(ikarus_l0::prefix::Prefix::new(d, size)?);
        let mut b = Self { d, view: false, p: DevicePtr { ptr: vm.ptr(), size: 0 }, vm: Some(vm) };
        b.grow(size, part)?;
        Ok(b)
    }
    pub(crate) fn grow(&mut self, size: usize, part: usize) -> Result<(), Box<dyn std::error::Error>> {
        let vm = self.vm.as_mut().ok_or("fester Puffer")?;
        while vm.mapped() < size { let to = (vm.mapped() + part).min(vm.capacity()); vm.extend(to)?; }
        self.p.size = size;
        Ok(())
    }
    /// # Safety
    /// Kein Befehl greift mehr auf den Bereich ab `size` zu.
    pub(crate) unsafe fn shrink(&mut self, size: usize) -> Result<(), Box<dyn std::error::Error>> {
        unsafe { self.vm.as_mut().ok_or("fester Puffer")?.trim(size)? };
        self.p.size = size;
        Ok(())
    }
    pub(crate) fn try_like(&self) -> Result<Self, Box<dyn std::error::Error>> {
        if let Some(vm) = &self.vm {
            return Self::prefix(self.d, vm.capacity(), self.p.size);
        }
        Self::try_new(self.d, self.p.size)
    }
    pub(crate) fn try_new(d: &'a Device, bytes: usize) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self { d, view: false, vm: None, p: d.alloc_device(bytes.max(64), 64)? })
    }
    pub fn new(d: &'a Device, bytes: usize) -> Self { Buf { d, view: false, vm: None, p: d.alloc_device(bytes.max(64), 64).expect("VRAM") } }
    /// Ausschnitt ab Byte `at`. Der Aufrufer hält den ganzen Puffer mindestens so lange wie den Ausschnitt.
    pub(crate) fn view(&self, at: usize, size: usize) -> Self {
        assert!(at + size <= self.p.size, "Ausschnitt {at}+{size} von {}", self.p.size);
        Buf { d: self.d, view: true, vm: None, p: DevicePtr { ptr: self.p.ptr.wrapping_byte_add(at), size } }
    }
    /// Platzhalter ohne Speicher, um eine Aufteilung nur auszumessen.
    pub(crate) fn nowhere(d: &'a Device, size: usize) -> Self { Buf { d, view: true, vm: None, p: DevicePtr { ptr: std::ptr::null_mut(), size } } }
    pub fn ptr(&self) -> *const c_void { self.p.ptr }
    /// Kopiert `data` hinein und wartet.
    pub fn put<T: Copy>(&self, l: &CmdList, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(n <= self.p.size);
        let mut h = self.d.alloc_host(n.max(64), 64).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, h.as_mut_slice().as_mut_ptr(), n) };
        unsafe { l.copy(self.p.ptr, h.ptr as *const c_void, n, None).unwrap() };
        l.sync().unwrap();
        unsafe { self.d.free(h.ptr as *mut c_void).unwrap() };
    }
    /// Liest `n` Werte ab Byte `off` zurück (wartet).
    pub fn get_at<T: Copy + Default>(&self, l: &CmdList, off: usize, n: usize) -> Vec<T> {
        let bytes = n * std::mem::size_of::<T>();
        assert!(off + bytes <= self.p.size);
        let h = self.d.alloc_host(bytes.max(64), 64).unwrap();
        unsafe { l.copy(h.ptr as *mut c_void, self.p.ptr.wrapping_byte_add(off), bytes, None).unwrap() };
        l.sync().unwrap();
        let mut v = vec![T::default(); n];
        unsafe { std::ptr::copy_nonoverlapping(h.ptr, v.as_mut_ptr() as *mut u8, bytes) };
        unsafe { self.d.free(h.ptr as *mut c_void).unwrap() };
        v
    }
    /// Liest `n` Werte zurück (wartet).
    pub fn get<T: Copy + Default>(&self, l: &CmdList, n: usize) -> Vec<T> {
        let bytes = n * std::mem::size_of::<T>();
        let h = self.d.alloc_host(bytes.max(64), 64).unwrap();
        unsafe { l.copy(h.ptr as *mut c_void, self.p.ptr, bytes, None).unwrap() };
        l.sync().unwrap();
        let mut v = vec![T::default(); n];
        unsafe { std::ptr::copy_nonoverlapping(h.ptr, v.as_mut_ptr() as *mut u8, bytes) };
        unsafe { self.d.free(h.ptr as *mut c_void).unwrap() };
        v
    }
}
/// Gesetzt, wenn eine Liste nicht mehr nachweislich leer ist (Sync-Fehler, DEVICE_LOST): Dann kann die GPU Puffer noch
/// benutzen. Puffer bleiben bis zum Prozessende belegt, statt unter laufender Arbeit freigegeben zu werden.
static UNCONFIRMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn keep_buffers() { UNCONFIRMED.store(true, std::sync::atomic::Ordering::Release); }

impl Drop for Buf<'_> {
    fn drop(&mut self) {
        if self.view { return; }
        let keep = UNCONFIRMED.load(std::sync::atomic::Ordering::Acquire);
        if let Some(vm) = self.vm.take() { if keep { std::mem::forget(vm); } return; }
        // Kein panic im Drop: Nach DEVICE_LOST schlägt auch das Freigeben fehl, beim Abwickeln wäre das ein Abbruch.
        if !keep && let Err(e) = unsafe { self.d.free(self.p.ptr) } { eprintln!("VRAM-Freigabe: {e}"); }
    }
}

/// Numeric comparisons and byte equality have distinct contracts.
pub fn finite_row(a: &[f32]) -> bool {
    !a.is_empty() && a.iter().all(|x| x.is_finite())
}

pub fn exact_row(a: &[f32], b: &[f32]) -> bool {
    !a.is_empty() && a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}

/// Infinite error cannot be swallowed by f32::max, unlike NaN.
pub fn max_error(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || !finite_row(a) || !finite_row(b) {
        return f32::INFINITY;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0., f32::max)
}

/// Relativer RMS-Fehler und größte absolute Abweichung, mit Ausgabe.
pub fn cmp(name: &str, a: &[f32], b: &[f32]) -> f32 {
    let mx = max_error(a, b);
    if !mx.is_finite() {
        eprintln!("{name} invalid comparison, lengths {} and {}", a.len(), b.len());
        return f32::INFINITY;
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (y as f64).powi(2);
    }
    let rel = (num / den.max(1e-30)).sqrt() as f32;
    println!("  {name:14} n={:8} rel_rms={rel:.2e} max_abs={mx:.2e}", a.len());
    if rel.is_finite() { rel } else { f32::INFINITY }
}

#[test]
fn exact_is_stricter_than_numeric_equality() {
    assert!(exact_row(&[-0.], &[-0.]));
    assert!(!exact_row(&[0.], &[-0.]));
    assert!(!exact_row(&[], &[]));
    assert!(!exact_row(&[1.], &[1., 1.]));
    assert!(!exact_row(&[f32::NAN], &[f32::NAN]));
    assert!(!exact_row(&[f32::INFINITY], &[f32::INFINITY]));
    assert_eq!(max_error(&[1.], &[1., 1.]), f32::INFINITY);
    assert_eq!(max_error(&[0.], &[-0.]), 0.);
    assert_eq!(cmp("ratio overflow", &[f32::MAX], &[0.]), f32::INFINITY);
}

#[test]
fn invalid_comparisons_cannot_disappear_in_max() {
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (a, b) in [(1., x), (x, 1.), (x, x)] {
            assert_eq!(0f32.max(cmp("invalid", &[a], &[b])), f32::INFINITY);
        }
    }
    assert_eq!(cmp("empty", &[], &[]), f32::INFINITY);
    assert_eq!(cmp("overflow", &[f32::MAX], &[-f32::MAX]), f32::INFINITY);
    assert_eq!(cmp("exact", &[1., -2.], &[1., -2.]), 0.);
    assert_eq!(cmp("finite", &[2.], &[1.]), 1.);
}
