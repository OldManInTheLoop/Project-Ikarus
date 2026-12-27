// The reference and device kernels specialize on this exact router layout.
pub fn check(c: &ikarus_loader::catalog::Config) {
    assert_eq!((c.n_main(), c.n_nextn), (40, 1));
    assert_eq!(
        (c.n_expert, c.n_expert_used, c.expert_ff, c.shared_ff),
        (256, 8, 512, 512),
        "unsupported Qwen4 expert layout"
    );
}
