//! Isolated one-frame-per-slot experiment. No device allocations.
use ikarus_kv::{MAX_CONTEXT, QSA_LAYERS, snapshot::LayerBytes};

const CHUNK: usize = 512; // resident_check and b_long
fn boundary(n: usize, c: usize) -> Option<usize> {
    n.checked_sub(1)?
        .checked_div(c)?
        .checked_mul(c)
        .filter(|&p| p > 0 && n <= MAX_CONTEXT)
}
fn image_bytes(pos: usize) -> usize {
    let l = LayerBytes::new(pos).unwrap();
    let recurrent = 4 * (30 * 32 * 128 * 128 + 30 * 3 * 8192 + 9 * 8192 + 10 * 3 * 128);
    recurrent + QSA_LAYERS * (l.tokens + l.status + l.index_keys)
}

// Stand-in for an indivisible Resident snapshot. Separate rolling checksums
// exercise all state components and history, not numerical model equivalence.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
struct State {
    components: [u64; 7],
    previous: [u32; 3],
    pos: usize,
}
impl State {
    fn feed(mut self, ids: &[u32]) -> Self {
        for &id in ids {
            for (i, h) in self.components.iter_mut().enumerate() {
                *h = h.rotate_left(9).wrapping_mul(65537)
                    ^ (u64::from(id) + i as u64 + self.pos as u64);
            }
            self.previous.rotate_left(1);
            self.previous[2] = id;
            self.pos += 1;
        }
        self
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    slot: usize,
    generation: u64,
    salt: Option<u64>,
}
struct Frame {
    owner: Identity,
    ids: Vec<u32>,
    image: State,
}
impl Frame {
    fn capture(owner: Identity, prompt: &[u32], remaining: usize) -> Option<Self> {
        let pos = boundary(prompt.len(), CHUNK)?;
        if image_bytes(pos) > remaining {
            return None;
        }
        Some(Self {
            owner,
            ids: prompt[..pos].to_vec(),
            image: State::default().feed(&prompt[..pos]),
        })
    }
    fn lookup(&self, owner: Identity, prompt: &[u32], free: bool, valid: bool) -> Option<&State> {
        (free
            && valid
            && owner == self.owner
            && self.ids.len() < prompt.len()
            && prompt.starts_with(&self.ids)
            && self.image.pos == self.ids.len())
        .then_some(&self.image)
    }
}

fn main() {
    let owner = Identity {
        slot: 0,
        generation: 1,
        salt: Some(7),
    };
    let original: Vec<u32> = (0..2561).collect();
    let mut history = original.clone();
    history.extend([99, 98, 97]);
    let charge = image_bytes(2560);
    let frame = Frame::capture(owner, &original, charge).unwrap();
    let (mut lost, mut saved, mut hits) = (0, 0, 0);
    for common in [0, 511, 512, 1024, 2048, 2559, 2560, 2561, 2563, 2564] {
        let mut branch = history[..common].to_vec();
        branch.extend([88888, 99999]);
        let baseline = if branch.starts_with(&history) {
            history.len()
        } else {
            0
        };
        let selected = frame
            .lookup(owner, &branch, true, true)
            .filter(|s| s.pos > baseline);
        let state = selected
            .cloned()
            .unwrap_or_else(|| State::default().feed(&branch[..baseline]));
        let resume = state.pos;
        assert_eq!(
            state.feed(&branch[resume..]),
            State::default().feed(&branch)
        );
        lost += common - baseline;
        saved += resume - baseline;
        hits += usize::from(selected.is_some());
        println!("common={common} baseline={baseline} resume={resume}");
    }
    println!(
        "extra_hits={hits}/10 lost={lost} recovered={saved} pinned_bytes={charge} B8={} extra_device_bytes=0",
        8 * charge
    );
    assert_eq!((hits, saved), (3, 7680));
}

#[test]
fn frame_is_bound_to_owner_and_exact_prefix() {
    let id = Identity {
        slot: 0,
        generation: 1,
        salt: None,
    };
    let mut ids = vec![1; 1025];
    let budget = image_bytes(1024);
    assert_eq!(boundary(512, 512), None);
    assert_eq!(boundary(1024, 512), Some(512));
    assert_eq!(boundary(1025, 0), None);
    assert!(Frame::capture(id, &ids, budget - 1).is_none());
    let f = Frame::capture(id, &ids, budget).unwrap();
    assert!(f.lookup(id, &ids, true, true).is_some());
    for wrong in [
        Identity { slot: 1, ..id },
        Identity {
            generation: 2,
            ..id
        },
        Identity {
            salt: Some(0),
            ..id
        },
    ] {
        assert!(f.lookup(wrong, &ids, true, true).is_none());
    }
    assert!(f.lookup(id, &ids, false, true).is_none());
    assert!(f.lookup(id, &ids, true, false).is_none());
    assert!(f.lookup(id, &ids[..1024], true, true).is_none());
    ids[1023] = 2;
    assert!(f.lookup(id, &ids, true, true).is_none());
}
#[test]
fn cold_equivalence() {
    main()
}
