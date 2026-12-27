use ikarus_adapter::{Adapter, Graph, Row};
use ikarus_scheduler::NewRequest;
use ikarus_server::backend::{BackendEvent, spawn_backend};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(3);
struct Gate {
    slots: usize,
    entered: Sender<usize>,
    release: Receiver<()>,
}

impl Graph for Gate {
    type Snapshot = ();
    fn shape(&self) -> (usize, usize, usize) {
        (self.slots, 512, 64)
    }
    fn step(
        &mut self,
        _: usize,
        start: usize,
        _: &[u32],
        last: bool,
    ) -> Result<Option<Row>, String> {
        self.entered.send(start).unwrap();
        self.release.recv_timeout(WAIT).map_err(|e| e.to_string())?;
        Ok(last.then(|| Row {
            logits: vec![0., 9., 0.],
            hidden: vec![0.],
        }))
    }
}

#[test]
fn cancel_in_queue_and_during_prefill_before_any_token() {
    for slots in [1, 8] {
        let (entered, steps) = channel();
        let (resume, release) = channel();
        let backend = spawn_backend(slots, 512, 64, "gate".into(), move || {
            Adapter::new(Gate {
                slots,
                entered,
                release,
            })
            .map_err(String::from)
        })
        .unwrap();
        let (running, a) = backend
            .submit_cancellable(NewRequest::new(1, vec![1; 180], 1))
            .unwrap();
        assert_eq!(steps.recv_timeout(WAIT).unwrap(), 0);
        let (queued, b) = backend
            .submit_cancellable(NewRequest::new(2, vec![1; 180], 1))
            .unwrap();
        a.clone().cancel();
        a.cancel();
        b.cancel();
        resume.send(()).unwrap();
        for rx in [queued, running] {
            loop {
                match rx.recv_timeout(WAIT).unwrap() {
                    BackendEvent::Submitted { .. } => continue,
                    BackendEvent::Cancelled => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
        }
        assert!(steps.try_recv().is_err());
        let next = backend.submit(NewRequest::new(3, vec![2; 16], 1)).unwrap();
        assert_eq!(steps.recv_timeout(WAIT).unwrap(), 0);
        resume.send(()).unwrap();
        loop {
            match next.recv_timeout(WAIT).unwrap() {
                BackendEvent::Submitted { .. } | BackendEvent::Token { .. } => continue,
                BackendEvent::Finished { .. } => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
}
