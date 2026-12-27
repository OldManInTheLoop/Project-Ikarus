//! Hintergrund-Worker: besitzt Adapter und Scheduler, nimmt Anfragen über einen
//! Kanal entgegen und liefert pro Request Token-/Terminalereignisse. Der Graph
//! (Resident auf der B70 oder ein CPU-Testgraph) wird innerhalb des Worker-
//! Threads gebaut, damit keine nicht-Send-fähigen GPU-Handles den Thread
//! wechseln müssen.

use ikarus_adapter::{Adapter, Graph};
use ikarus_scheduler::{
    CancelReason, Clock, FinishReason, NewRequest, RequestEvent, RequestId, Scheduler, Usage,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, RecvTimeoutError, TryRecvError, TrySendError, channel, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum BackendEvent {
    /// Scheduler-Request-ID, die `submit_one` vergeben hat; erlaubt die
    /// Korrelation von HTTP-Trace und `IKARUS_STEP`-Request-Datensatz.
    Submitted {
        request_id: RequestId,
    },
    Token {
        token: u32,
        logprob: Option<f32>,
        generated_index: u32,
        /// Prompt tokens taken from the cache. A text stop ends the request before `Finished` brings the usage.
        cached: usize,
    },
    Finished {
        /// Previously emitted token IDs belonging to the matched hidden stop.
        trim_tokens: usize,
        reason: FinishReason,
        usage: Usage,
    },
    Cancelled,
    Failed {
        message: String,
    },
    /// Nothing was computed or kept; the same request can succeed later.
    Busy {
        message: String,
    },
}

/// Per submission, independent of scheduler ID assignment. Dropping is inert.
#[derive(Clone, Default)]
pub struct CancelHandle(Arc<AtomicBool>);

impl CancelHandle {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

struct Submit {
    cancel: CancelHandle,
    request: NewRequest,
    events: Sender<BackendEvent>,
}

enum Control {
    Submit(Submit),
    Shutdown,
}

/// Start of the step in flight, in milliseconds since creation plus one. Zero while idle.
struct StepWatch(Instant, AtomicU64);
impl StepWatch {
    fn new() -> Arc<Self> {
        Arc::new(Self(Instant::now(), AtomicU64::new(0)))
    }
    fn begin(&self) {
        self.1.store(self.0.elapsed().as_millis() as u64 + 1, Ordering::Release);
    }
    fn end(&self) {
        self.1.store(0, Ordering::Release);
    }
    fn age(&self) -> Duration {
        match self.1.load(Ordering::Acquire) {
            0 => Duration::ZERO,
            t => self.0.elapsed().saturating_sub(Duration::from_millis(t - 1)),
        }
    }
}

pub struct BackendHandle {
    pub(crate) monitor: Arc<std::sync::OnceLock<crate::monitor::Monitor>>,
    /// Initiale Graph-Stats (Experten im VRAM, CPU-Worker) sofort ab Start für den Monitor.
    initial_graph_stats: ikarus_adapter::GraphStats,
    /// Dasselbe für die Gespräche, die schon auf der SSD liegen.
    initial_kv: ikarus_adapter::KvView,
    alive: Arc<AtomicBool>,
    closing: AtomicBool,
    step: Arc<StepWatch>,
    control: SyncSender<Control>,
    worker: Option<JoinHandle<()>>,
    slots: usize,
    context: usize,
    chunk: usize,
    model: String,
}

struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl BackendHandle {
    pub fn enable_monitor(&self, mode: String) {
        self.enable_monitor_with_device(mode, None);
    }
    /// Aktiviert den Monitor mit PCI-Device-ID der Zielkarte (z. B. 0xe223 für B70).
    pub fn enable_monitor_with_device(&self, mode: String, pci_device_id: Option<u32>) {
        self.monitor.get_or_init(|| {
            crate::monitor::Monitor::with_device(mode, pci_device_id, self.initial_graph_stats, self.initial_kv.clone())
        });
    }
    pub fn submit(&self, request: NewRequest) -> Result<Receiver<BackendEvent>, String> {
        self.submit_cancellable(request).map(|(rx, _)| rx)
    }

    pub fn submit_cancellable(
        &self,
        request: NewRequest,
    ) -> Result<(Receiver<BackendEvent>, CancelHandle), String> {
        let cancel = CancelHandle::default();
        let (tx, rx) = channel();
        self.control
            .try_send(Control::Submit(Submit {
                request,
                events: tx,
                cancel: cancel.clone(),
            }))
            .map_err(|e| match e {
                TrySendError::Full(_) => "Backend-Warteschlange ist voll".to_string(),
                TrySendError::Disconnected(_) => "Backend-Thread ist beendet".to_string(),
            })?;
        Ok((rx, cancel))
    }
    /// Cancel everything between two steps and end the worker. Dropping the handle waits.
    pub fn begin_shutdown(&self) {
        self.closing.store(true, Ordering::Release);
        let _ = self.control.try_send(Control::Shutdown);
    }
    pub(crate) fn is_accepting(&self) -> bool {
        !self.closing.load(Ordering::Acquire)
    }
    /// How long the worker has been inside its current device step.
    pub fn step_age(&self) -> Duration {
        self.step.age()
    }
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
    pub fn alive_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.alive)
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn context(&self) -> usize {
        self.context
    }
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    pub fn model(&self) -> &str {
        &self.model
    }
}

impl Drop for BackendHandle {
    fn drop(&mut self) {
        let _ = self.control.send(Control::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

struct WallClock {
    start: Instant,
}
impl WallClock {
    fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}
impl Clock for WallClock {
    fn now(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }
}

/// Startet den Worker mit einem frisch gebauten Adapter. `make` läuft im
/// Worker-Thread; der Modell- und Geräteaufbau bleibt damit auf einem Thread.
/// Der Rückgabewert wartet, bis der Adapter bereit ist, damit Modellfehler vor
/// dem Öffnen des HTTP-Ports sichtbar werden.
pub fn spawn_backend<F, G>(
    slots: usize,
    context: usize,
    chunk: usize,
    model: String,
    make: F,
) -> Result<BackendHandle, String>
where
    F: FnOnce() -> Result<Adapter<G>, String> + Send + 'static,
    G: Graph + 'static,
{
    let (control_tx, control_rx) = sync_channel(256);
    let (ready_tx, ready_rx) = channel::<Result<(usize, ikarus_adapter::GraphStats, ikarus_adapter::KvView), String>>();
    let monitor = Arc::new(std::sync::OnceLock::new());
    let stats = monitor.clone();
    let step = StepWatch::new();
    let watch = step.clone();
    let alive = Arc::new(AtomicBool::new(true));
    let worker_alive = alive.clone();
    let worker = std::thread::Builder::new()
        .name("ikarus-backend".into())
        .spawn(move || {
            let _alive_guard = AliveGuard(worker_alive);
            let adapter = match make() {
                Ok(a) => a,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let scheduler = match adapter.scheduler() {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("Scheduler-Konfiguration: {e:?}")));
                    return;
                }
            };
            let _ = ready_tx.send(Ok((
                slots.min(scheduler.config().max_active_requests),
                adapter.graph_stats(),
                adapter.kv_view(),
            )));
            run_worker(adapter, scheduler, control_rx, stats, watch);
        })
        .map_err(|e| format!("Backend-Thread konnte nicht starten: {e}"))?;

    match ready_rx.recv() {
        Ok(Ok((slots, initial_graph_stats, initial_kv))) => Ok(BackendHandle {
            monitor,
            initial_graph_stats,
            initial_kv,
            alive,
            closing: AtomicBool::new(false),
            step,
            control: control_tx,
            worker: Some(worker),
            slots,
            context,
            chunk,
            model,
        }),
        Ok(Err(e)) => {
            let _ = worker.join();
            Err(e)
        }
        Err(_) => Err("Backend-Thread hat sich vor der Bereitschaft beendet".into()),
    }
}

/// The number: prompt tokens taken from the cache, known from admission on.
type ActiveRequests = HashMap<RequestId, (Sender<BackendEvent>, CancelHandle, usize)>;

fn fail_all(active: &mut ActiveRequests, message: &str) {
    for (_, (tx, ..)) in active.drain() {
        let _ = tx.send(BackendEvent::Failed {
            message: message.to_string(),
        });
    }
}

fn run_worker<G: Graph>(
    mut adapter: Adapter<G>,
    mut scheduler: Scheduler,
    control_rx: Receiver<Control>,
    monitor: Arc<std::sync::OnceLock<crate::monitor::Monitor>>,
    watch: Arc<StepWatch>,
) {
    // Opt-in metadata only. No prompts, model output, salts or token IDs.
    let trace = std::env::var_os("IKARUS_STEP_TRACE").as_deref() == Some("1".as_ref());
    let clock = WallClock::new();
    let mut active: ActiveRequests = HashMap::new();
    let mut shutting_down = false;

    loop {
        if shutting_down && active.is_empty() {
            break;
        }
        // Wenn nichts zu tun ist, blockierend auf den nächsten Request warten.
        if !scheduler.has_pending_work() && active.is_empty() && !shutting_down {
            // Ruhende Gespräche verlassen das VRAM auch dann, wenn keine Anfrage mehr kommt. Einen Fehler meldet der nächste Schritt.
            watch.begin();
            let wait = adapter.rest_idle(&clock).ok().flatten();
            watch.end();
            if let Some(m) = monitor.get() { m.set_graph_stats(adapter.graph_stats(), adapter.kv_view()); }
            // Was auf die SSD soll, geht stückweise dorthin. Zwischen zwei Stücken kommt eine neue Anfrage zum Zug.
            let wait = if adapter.storing() {
                watch.begin();
                adapter.store_some();
                watch.end();
                Some(Duration::ZERO)
            } else { wait };
            let next = match wait {
                Some(t) => control_rx.recv_timeout(t),
                None => control_rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match next {
                Ok(Control::Submit(s)) => submit_one(&mut scheduler, &clock, &mut active, s),
                Ok(Control::Shutdown) => {
                    shutting_down = true;
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            loop {
                match control_rx.try_recv() {
                    Ok(Control::Submit(s)) => submit_one(&mut scheduler, &clock, &mut active, s),
                    Ok(Control::Shutdown) => {
                        shutting_down = true;
                        let ids: Vec<RequestId> = active.keys().copied().collect();
                        for id in ids {
                            let _ = adapter.cancel(
                                &mut scheduler,
                                id,
                                CancelReason::ServerShutdown,
                                &clock,
                            );
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        shutting_down = true;
                        break;
                    }
                }
            }
        }
        // A long prefill may produce no token for many ticks. Observe disconnects
        // here as well as on send failure. Scheduler events retire the sender.
        for (&id, (_, cancel, _)) in &active {
            if cancel.cancelled() {
                let _ = adapter.cancel(&mut scheduler, id, CancelReason::ClientDisconnect, &clock);
            }
        }
        if active.is_empty() && !scheduler.has_pending_work() {
            if shutting_down {
                break;
            }
            continue;
        }

        let start = (trace || monitor.get().is_some()).then(|| clock.now());
        // Aktive Kartenenergie nur um den eigentlichen Rechenschritt erfassen (ohne Leerlauf).
        let e0 = monitor.get().and_then(|m| m.energy_uj());
        watch.begin();
        let step = adapter.tick(&mut scheduler, &clock);
        watch.end();
        let e1 = monitor.get().and_then(|m| m.energy_uj());
        let tick_energy_uj = match (e0, e1) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => 0,
        };
        if let Some(m) = monitor.get() {
            m.set_graph_stats(adapter.graph_stats(), adapter.kv_view());
        }
        let end = start.map(|_| clock.now());
        // Always consume the queue, even when tracing is off. A tick holds a decode round and a share of a
        // prefill pass, so each step brings its own time.
        let observations: Vec<_> = scheduler.take_observations().collect();
        let (step_count, total_step_ns): (u64, u64) = observations.iter().fold((0, 0), |acc, o| {
            match o {
                ikarus_scheduler::Observation::Step(s) => {
                    (acc.0 + 1, acc.1 + s.compute_ns + s.sample_ns)
                }
                _ => acc,
            }
        });
        for observation in observations {
            if let (Some(begin), Some(finish)) = (start, end) {
                use ikarus_scheduler::Observation;
                if let (Some(m), Observation::Step(s)) = (monitor.get(), &observation) {
                    let step_ns = s.compute_ns + s.sample_ns;
                    let energy_share = if total_step_ns > 0 {
                        ((tick_energy_uj as u128 * step_ns as u128) / total_step_ns as u128) as u64
                    } else if step_count > 0 {
                        tick_energy_uj / step_count
                    } else {
                        0
                    };
                    m.step(
                        s.prefill_tokens,
                        s.decode_tokens,
                        s.verify_rows,
                        s.item_count,
                        step_ns,
                        energy_share,
                    );
                }
                if !trace {
                    continue;
                }
                use std::io::Write;
                let record = match observation {
                    Observation::Step(s) => serde_json::json!({
                        "event":"step","step":s.step_id,"requests":s.request_ids,
                        "items":s.item_count,"cold":s.prefill_tokens-s.resumed_prefill_tokens,
                        "resumed":s.resumed_prefill_tokens,"decode":s.decode_tokens,"verify_rows":s.verify_rows,
                        "compute_ns":s.compute_ns,"sample_ns":s.sample_ns,
                        "tick_begin_ns":begin,"tick_end_ns":finish
                    }),
                    Observation::Request(r) => serde_json::json!({
                        "event":"request","request":r.request_id,"submitted_ns":r.submitted_at,
                        "admitted_ns":r.admitted_at,"first_token_ns":r.first_token_at,
                        "terminal_ns":r.terminal_at,"cached":r.usage.cached_prompt_tokens
                    }),
                };
                let _ = writeln!(std::io::stderr().lock(), "IKARUS_STEP {record}");
            }
        }
        if let Err(e) = step {
            let msg = match adapter.failure() {
                Some(detail) => format!("Backend-Fehler: {e:?} ({detail})"),
                None => format!("Backend-Fehler: {e:?}"),
            };
            fail_all(&mut active, &msg);
            eprintln!("{msg}");
            // Ein Fehler nach einer Submission ist für den Graphen fatal. Der
            // Worker beendet sich, damit kein Slot mit unklarem Zustand weiterläuft.
            return;
        }
        for ev in scheduler.drain_events() {
            match ev {
                RequestEvent::Admitted { request_id, cached_prefix_tokens, .. } => {
                    if let Some(a) = active.get_mut(&request_id) { a.2 = cached_prefix_tokens; }
                }
                RequestEvent::Token {
                    request_id,
                    token,
                    logprob,
                    generated_index,
                    ..
                } => {
                    if let Some((tx, _, cached)) = active.get(&request_id)
                        && tx
                            .send(BackendEvent::Token {
                                token,
                                logprob,
                                generated_index,
                                cached: *cached,
                            })
                            .is_err()
                    {
                        // Client hat die Verbindung geschlossen: Request abbrechen.
                        active.remove(&request_id);
                        let _ = adapter.cancel(
                            &mut scheduler,
                            request_id,
                            CancelReason::ClientDisconnect,
                            &clock,
                        );
                    }
                }
                RequestEvent::Finished {
                    request_id,
                    reason,
                    usage,
                    ..
                } => {
                    if let Some((tx, ..)) = active.remove(&request_id) {
                        let _ = tx.send(BackendEvent::Finished {
                            reason,
                            usage,
                            trim_tokens: 0,
                        });
                    }
                }
                RequestEvent::Cancelled { request_id, .. } => {
                    if let Some((tx, ..)) = active.remove(&request_id) {
                        let _ = tx.send(BackendEvent::Cancelled);
                    }
                }
                RequestEvent::Failed { request_id, error, .. } => {
                    // Tell callers that a smaller request or a later retry can succeed.
                    let event = match error {
                        ikarus_scheduler::RequestError::KvCapacity { retryable: true } => BackendEvent::Busy {
                            message: "KV-Speicher erschöpft, später erneut versuchen".into(),
                        },
                        e => BackendEvent::Failed {
                            message: format!("Anfrage im Scheduler fehlgeschlagen: {e:?}"),
                        },
                    };
                    if let Some((tx, ..)) = active.remove(&request_id) {
                        let _ = tx.send(event);
                    }
                }
                _ => {}
            }
        }
        if !scheduler.has_pending_work() && active.is_empty() {
            // nichts mehr offen; nächste Runde blockiert auf recv
            continue;
        }
    }
    // systemd wartet 60 s auf das Ende.
    adapter.store_all(Duration::from_secs(40));
}

fn submit_one(
    scheduler: &mut Scheduler,
    clock: &WallClock,
    active: &mut ActiveRequests,
    s: Submit,
) {
    if s.cancel.cancelled() {
        let _ = s.events.send(BackendEvent::Cancelled);
        return;
    }
    match scheduler.submit(s.request, clock.now()) {
        Ok(id) => {
            if crate::trace::enabled() {
                let _ = s.events.send(BackendEvent::Submitted { request_id: id });
            }
            active.insert(id, (s.events, s.cancel, 0));
        }
        Err(e) => {
            use ikarus_scheduler::SubmitError as E;
            let message = format!("Anfrage abgelehnt: {e:?}");
            let _ = s.events.send(match e {
                E::QueueFull | E::ClientQuotaExceeded | E::SchedulerShuttingDown => {
                    BackendEvent::Busy { message }
                }
                _ => BackendEvent::Failed { message },
            });
        }
    }
}
