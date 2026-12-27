use super::*;
fn tokens(events: &[RequestEvent], id: RequestId) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| match e {
            RequestEvent::Token { request_id, token, .. } if *request_id == id => Some(*token),
            _ => None,
        })
        .collect()
}
fn ask(a: &mut Adapter<Cpu>, s: &mut Scheduler, ids: Vec<u32>) -> (usize, Vec<u32>) {
    let id = s.submit(NewRequest::new(1, ids, 6), 0).unwrap();
    let events = run(a, s);
    (park_tests::cached(&events, id), tokens(&events, id))
}
fn cold(ids: Vec<u32>) -> Vec<u32> {
    let (mut a, mut s) = setup(1);
    ask(&mut a, &mut s, ids).1
}
fn consistent(a: &Adapter<Cpu>) {
    for (s, g) in a.kv.slots.iter().zip(&a.exec.graph.states) {
        assert!(g.starts_with(&s.ids), "slot IDs ahead of the device");
    }
}
// The client sends the history back without the reply's thinking.
fn next_turn(prompt: &[u32]) -> Vec<u32> {
    [prompt, &[7, 7, 7]].concat()
}

#[test]
fn next_turn_without_thinking_resumes_at_the_prompt_end() {
    let prompt = vec![3; 9];
    let cold = cold(next_turn(&prompt));
    let (a, _) = setup(1);
    let mut a = a.with_turn_marks(1);
    let mut s = a.scheduler().unwrap();
    assert_eq!(ask(&mut a, &mut s, prompt.clone()).0, 0);
    let (cached, got) = ask(&mut a, &mut s, next_turn(&prompt));
    assert_eq!((cached, a.turn_marks()), (prompt.len(), (2, 1)));
    assert_eq!(got, cold);
    consistent(&a);
}

#[test]
fn without_marks_only_a_full_history_is_reused() {
    let (mut a, mut s) = setup(1);
    ask(&mut a, &mut s, vec![3; 9]);
    assert_eq!(ask(&mut a, &mut s, next_turn(&[3; 9])).0, 0);
}

#[test]
fn full_history_wins_over_the_mark() {
    let (a, _) = setup(1);
    let mut a = a.with_turn_marks(1);
    let mut s = a.scheduler().unwrap();
    ask(&mut a, &mut s, vec![3; 9]);
    let full = [&a.kv.slots[0].ids[..], &[7]].concat();
    assert_eq!(ask(&mut a, &mut s, full.clone()).0, full.len() - 1);
    assert_eq!(a.turn_marks().1, 0);
}

#[test]
fn mark_dies_with_the_slot_contents() {
    let (a, _) = setup(1);
    let mut a = a.with_turn_marks(1);
    let mut s = a.scheduler().unwrap();
    ask(&mut a, &mut s, vec![3; 9]);
    ask(&mut a, &mut s, vec![4; 9]);
    assert_eq!(ask(&mut a, &mut s, next_turn(&[3; 9])).0, 0);
    assert_eq!(a.turn_marks().1, 0);
    consistent(&a);
}

#[test]
fn short_prompts_get_no_mark() {
    let (a, _) = setup(1);
    let mut a = a.with_turn_marks(10);
    let mut s = a.scheduler().unwrap();
    ask(&mut a, &mut s, vec![3; 9]);
    assert_eq!(ask(&mut a, &mut s, next_turn(&[3; 9])).0, 0);
    assert_eq!(a.turn_marks(), (1, 0));
}

// Eight conversations at once, each next turn without the reply, with parking and batching.
#[test]
fn all_conversations_resume_in_their_own_slot() {
    for slots in [2, 4, 8] {
        let (a, _) = setup(slots);
        let mut a = a.with_batching(true).with_parking(16, 1 << 20).unwrap().with_turn_marks(1);
        let mut s = a.scheduler().unwrap();
        let prompts: Vec<Vec<u32>> = (1..=slots as u32).map(|i| vec![i; 5 + i as usize]).collect();
        for p in &prompts {
            s.submit(NewRequest::new(1, p.clone(), 6), 0).unwrap();
        }
        run(&mut a, &mut s);
        let ids: Vec<_> = prompts.iter().map(|p| s.submit(NewRequest::new(1, next_turn(p), 6), 1).unwrap()).collect();
        let events = run(&mut a, &mut s);
        for (id, p) in ids.into_iter().zip(&prompts) {
            assert_eq!(park_tests::cached(&events, id), p.len(), "slots {slots}");
            let cold = cold(next_turn(p));
            assert_eq!(tokens(&events, id), cold);
        }
        assert_eq!(a.kv.park.saves, 0);
        consistent(&a);
    }
}

// MTP rows run past the prompt end. The mark must still hold the state before the reply.
#[test]
fn mark_survives_mtp_batch_fallback() {
    let run_round = |marks: bool| {
        let (a, _) = setup(2);
        let a = a.with_batching(true).with_mtp_batch_fallback(true)
            .with_verification(DraftSource::Mtp, 3).unwrap();
        let mut s = a.scheduler().unwrap();
        let mut a = if marks { a.with_turn_marks(1) } else { a };
        let prompts: Vec<Vec<u32>> = (1..=2u32).map(|i| vec![i; 6]).collect();
        for p in &prompts {
            s.submit(NewRequest::new(1, p.clone(), 12), 0).unwrap();
        }
        run(&mut a, &mut s);

        let ids: Vec<_> = prompts.iter().map(|p| s.submit(NewRequest::new(1, next_turn(p), 12), 1).unwrap()).collect();
        let events = run(&mut a, &mut s);
        consistent(&a);
        ids.into_iter().map(|id| (park_tests::cached(&events, id), tokens(&events, id))).collect::<Vec<_>>()
    };
    let (with, without) = (run_round(true), run_round(false));
    for (w, o) in with.iter().zip(&without) {
        assert_eq!((w.0, o.0), (6, 0));
        assert_eq!(w.1, o.1);
    }
}
