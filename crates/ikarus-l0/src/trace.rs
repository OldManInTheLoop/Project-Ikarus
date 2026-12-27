//! Zeitstempel der Karte je Kernel und Kopie, ohne Synchronisation dazwischen. Nur zum Messen: `start`, Arbeit, Listen
//! synchronisieren, `take`. Ist die Messung aus, kostet sie je Start eine Abfrage eines Schalters.

use crate::{sys::*, Device, Event, EventPool, Result, ZeError};
use std::sync::{atomic::{AtomicBool, Ordering}, Mutex};

static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);

struct State { events: Vec<Event>, _pool: EventPool, log: Vec<(String, usize, u64, Handle)> }
// SAFETY: Die Griffe werden nur unter der Sperre benutzt.
unsafe impl Send for State {}

/// Zeiten in ns auf der Uhr der Karte. `queued`: Moment, in dem der Host den Befehl angehängt hat, umgerechnet.
#[derive(Clone, Debug)]
pub struct Span { pub name: String, pub list: usize, pub start: f64, pub end: f64, pub queued: f64 }

fn host_ns(d: &Device) -> Result<(u64, u64)> {
    let (mut h, mut g) = (0, 0);
    ze!(zeDeviceGetGlobalTimestamps(d.dev, &mut h, &mut g))?;
    Ok((h, g))
}

fn now() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Schaltet die Messung für höchstens `most` Befehle ein; weitere laufen ohne Zeitstempel.
pub fn start(d: &Device, most: u32) -> Result<()> {
    let mut s = STATE.lock().unwrap();
    if s.as_ref().is_none_or(|s| s.events.len() < most as usize) {
        let desc = ze_event_pool_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, p_next: std::ptr::null(),
            flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, count: most };
        let (mut p, mut dev) = (std::ptr::null_mut(), d.dev);
        ze!(zeEventPoolCreate(d.ctx, &desc, 1, &mut dev, &mut p))?;
        let pool = EventPool { h: p };
        // Ohne Host-Scope: Ein Signal soll keinen Cache leeren, den der normale Lauf nicht leert.
        let events = (0..most).map(|index| {
            let desc = ze_event_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_DESC, p_next: std::ptr::null(), index, signal: 0, wait: 0 };
            let mut e = std::ptr::null_mut();
            ze!(zeEventCreate(pool.h, &desc, &mut e))?;
            Ok(Event { h: e })
        }).collect::<Result<_>>()?;
        *s = Some(State { events, _pool: pool, log: Vec::new() });
    }
    let s = s.as_mut().unwrap();
    for e in &s.events[..s.log.len()] { e.reset()?; }
    s.log.clear();
    ON.store(true, Ordering::Release);
    Ok(())
}

/// Ereignis für den nächsten Befehl: `own`, wenn er schon eines hat, sonst eines der Messung, null ohne Messung.
pub(crate) fn signal(list: Handle, own: Handle, name: impl FnOnce() -> String) -> Handle {
    if !ON.load(Ordering::Relaxed) { return own; }
    let mut s = STATE.lock().unwrap();
    let Some(s) = s.as_mut() else { return own };
    let Some(e) = s.events.get(s.log.len()) else { return own };
    let h = if own.is_null() { e.h } else { own };
    s.log.push((name(), list as usize, now(), h));
    h
}

/// Beendet die Messung. Alle Listen müssen synchronisiert sein.
pub fn take(d: &Device) -> Result<Vec<Span>> {
    ON.store(false, Ordering::Release);
    // SAFETY: reine Datenstruktur, Nullbelegung gültig. Diese Fassung meldet Takte je Sekunde statt gerundeter ns je Takt.
    let mut p: ze_device_properties_t = unsafe { std::mem::zeroed() };
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    ze!(zeDeviceGetProperties(d.dev, &mut p))?;
    let ns = 1e9 / p.timer_resolution as f64;
    let mask = |bits: u32| if bits >= 64 { u64::MAX } else { (1 << bits) - 1 };
    let bits = mask(p.kernel_timestamp_valid_bits.min(p.timestamp_valid_bits));
    let (a, (_, card)) = (now(), host_ns(d)?);
    let host = (a + now()) / 2;
    let s = STATE.lock().unwrap();
    let s = s.as_ref().ok_or(ZeError { call: "trace", code: 1 })?;
    // Alles rückwärts von jetzt aus, so stört ein Überlauf des Zählers nicht.
    let back = |t: u64| -((card.wrapping_sub(t) & bits) as f64 * ns);
    s.log.iter().map(|(name, list, q, e)| {
        let mut r = ze_kernel_timestamp_result_t::default();
        ze!(zeEventQueryKernelTimestamp(*e, &mut r))?;
        Ok(Span { name: name.clone(), list: *list, start: back(r.global[0]), end: back(r.global[1]), queued: *q as f64 - host as f64 })
    }).collect()
}
