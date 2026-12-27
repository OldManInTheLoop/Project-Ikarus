//! Minimales io_uring für Lesezugriffe (rohe Syscalls, Layouts aus linux/io_uring.h).

use std::sync::atomic::{AtomicU32, Ordering};

#[repr(C)] #[derive(Default)]
struct SqOff { head: u32, tail: u32, ring_mask: u32, ring_entries: u32, flags: u32, dropped: u32, array: u32, resv1: u32, user_addr: u64 }
#[repr(C)] #[derive(Default)]
struct CqOff { head: u32, tail: u32, ring_mask: u32, ring_entries: u32, overflow: u32, cqes: u32, flags: u32, resv1: u32, user_addr: u64 }
#[repr(C)] #[derive(Default)]
struct Params { sq_entries: u32, cq_entries: u32, flags: u32, sq_thread_cpu: u32, sq_thread_idle: u32, features: u32, wq_fd: u32, resv: [u32; 3], sq_off: SqOff, cq_off: CqOff }
#[repr(C)]
struct Sqe { opcode: u8, flags: u8, ioprio: u16, fd: i32, off: u64, addr: u64, len: u32, rw_flags: u32, user_data: u64, buf_index: u16, personality: u16, splice_fd_in: i32, addr3: u64, pad: u64 }
#[repr(C)]
struct Cqe { user_data: u64, res: i32, flags: u32 }

const OP_READ: u8 = 22;
const OFF_SQ_RING: i64 = 0;
const OFF_CQ_RING: i64 = 0x800_0000;
const OFF_SQES: i64 = 0x1000_0000;
const ENTER_GETEVENTS: u32 = 1;

struct Map { p: *mut u8, len: usize }
impl Drop for Map { fn drop(&mut self) { unsafe { libc::munmap(self.p as *mut _, self.len); } } }

pub struct Ring {
    fd: i32,
    _sq: Map, _cq: Map, sqes: Map,
    sq_head: *const AtomicU32, sq_tail: *const AtomicU32, sq_mask: u32, sq_array: *mut u32,
    cq_head: *const AtomicU32, cq_tail: *const AtomicU32, cq_mask: u32, cqes: *const Cqe,
    pub entries: u32,
}
unsafe impl Send for Ring {}

fn map(fd: i32, len: usize, off: i64) -> std::io::Result<Map> {
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_POPULATE, fd, off) };
    if p == libc::MAP_FAILED { return Err(std::io::Error::last_os_error()); }
    Ok(Map { p: p as *mut u8, len })
}

impl Ring {
    pub fn new(entries: u32) -> std::io::Result<Self> {
        let mut p = Params::default();
        let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, &mut p as *mut Params) } as i32;
        if fd < 0 { return Err(std::io::Error::last_os_error()); }
        let sq_len = p.sq_off.array as usize + p.sq_entries as usize * 4;
        let cq_len = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<Cqe>();
        let sq = map(fd, sq_len, OFF_SQ_RING)?;
        let cq = map(fd, cq_len, OFF_CQ_RING)?;
        let sqes = map(fd, p.sq_entries as usize * std::mem::size_of::<Sqe>(), OFF_SQES)?;
        unsafe {
            let at = |m: &Map, o: u32| m.p.add(o as usize);
            Ok(Ring {
                fd,
                sq_head: at(&sq, p.sq_off.head) as *const AtomicU32, sq_tail: at(&sq, p.sq_off.tail) as *const AtomicU32,
                sq_mask: *(at(&sq, p.sq_off.ring_mask) as *const u32), sq_array: at(&sq, p.sq_off.array) as *mut u32,
                cq_head: at(&cq, p.cq_off.head) as *const AtomicU32, cq_tail: at(&cq, p.cq_off.tail) as *const AtomicU32,
                cq_mask: *(at(&cq, p.cq_off.ring_mask) as *const u32), cqes: at(&cq, p.cq_off.cqes) as *const Cqe,
                entries: p.sq_entries, _sq: sq, _cq: cq, sqes,
            })
        }
    }

    /// Reiht einen Lesevorgang ein. Liefert false, wenn die Warteschlange voll ist.
    /// # Safety
    /// `buf` muss für `len` Bytes gültig bleiben, bis die Vervollständigung abgeholt ist.
    pub unsafe fn push_read(&mut self, fd: i32, buf: *mut u8, len: u32, off: u64, user: u64) -> bool {
        unsafe {
            let head = (*self.sq_head).load(Ordering::Acquire);
            let tail = (*self.sq_tail).load(Ordering::Relaxed);
            if tail.wrapping_sub(head) >= self.entries { return false; }
            let i = tail & self.sq_mask;
            let sqe = (self.sqes.p as *mut Sqe).add(i as usize);
            sqe.write(Sqe { opcode: OP_READ, flags: 0, ioprio: 0, fd, off, addr: buf as u64, len, rw_flags: 0, user_data: user, buf_index: 0, personality: 0, splice_fd_in: 0, addr3: 0, pad: 0 });
            *self.sq_array.add(i as usize) = i;
            (*self.sq_tail).store(tail.wrapping_add(1), Ordering::Release);
            true
        }
    }

    /// Anzahl noch nicht vom Kernel übernommener SQEs.
    pub fn pending_sq(&self) -> u32 {
        unsafe {
            (*self.sq_tail)
                .load(Ordering::Relaxed)
                .wrapping_sub((*self.sq_head).load(Ordering::Acquire))
        }
    }

    /// Neon-2 (P0 R1): Zieht nicht übergebene SQEs zurück (sicher ohne SQPOLL-Thread, wie Basalt `withdraw_pending`).
    pub fn withdraw_sq(&mut self) -> u32 {
        unsafe {
            let head = (*self.sq_head).load(Ordering::Acquire);
            let tail = (*self.sq_tail).load(Ordering::Relaxed);
            let withdrawn = tail.wrapping_sub(head);
            (*self.sq_tail).store(head, Ordering::Release);
            withdrawn
        }
    }

    /// Übergibt alles Eingereihte und wartet auf mindestens `min_complete` Vervollständigungen.
    /// Liefert die Zahl vom Kernel übernommener SQEs.
    pub fn submit(&mut self, min_complete: u32) -> std::io::Result<u32> {
        let pending = self.pending_sq();
        loop {
            let r = unsafe { libc::syscall(libc::SYS_io_uring_enter, self.fd, pending, min_complete, ENTER_GETEVENTS, std::ptr::null::<u8>(), 0usize) };
            if r >= 0 { return Ok(r as u32); }
            // EINTR meldet der Kernel nur, wenn er noch keinen Auftrag übernommen hat: gefahrlos wiederholen.
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted { return Err(err); }
        }
    }

    /// Neon-2 (P0 R1): Wartet ohne neue SQE-Übergabe auf mindestens `min_complete` laufende CQEs (mit EINTR-Retry).
    pub fn wait_cqe(&mut self, min_complete: u32) -> std::io::Result<()> {
        loop {
            let r = unsafe { libc::syscall(libc::SYS_io_uring_enter, self.fd, 0u32, min_complete, ENTER_GETEVENTS, std::ptr::null::<u8>(), 0usize) };
            if r >= 0 { return Ok(()); }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted { continue; }
            return Err(err);
        }
    }

    /// Holt eine Vervollständigung ab: (user_data, Ergebnis).
    pub fn pop(&mut self) -> Option<(u64, i32)> {
        unsafe {
            let head = (*self.cq_head).load(Ordering::Relaxed);
            let tail = (*self.cq_tail).load(Ordering::Acquire);
            if head == tail { return None; }
            let c = &*self.cqes.add((head & self.cq_mask) as usize);
            let v = (c.user_data, c.res);
            (*self.cq_head).store(head.wrapping_add(1), Ordering::Release);
            Some(v)
        }
    }
}

impl Drop for Ring { fn drop(&mut self) { unsafe { libc::close(self.fd); } } }
