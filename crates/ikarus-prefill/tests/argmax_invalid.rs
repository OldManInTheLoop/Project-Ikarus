#![cfg(feature = "level-zero")]
use ikarus_l0::Device;
use ikarus_prefill::xmx::Xmx;
#[test]
#[ignore = "requires exclusive B70"]
fn invalid_argmax_is_visible_to_host() {
    let d = Device::open(0xe223).unwrap();
    let x = Xmx::load(&d).unwrap();
    let l = d.compute_list(true).unwrap();
    // A non-winning NaN must invalidate the whole row. -Inf can mask a token.
    let input = [1f32, 2., f32::NAN, 3., f32::NEG_INFINITY, 2., 2., 1.];
    let mut values = [0f32; 2];
    let mut ids = [0u32; 2];
    let a = d.alloc_device(32, 64).unwrap();
    let b = d.alloc_device(16, 64).unwrap();
    unsafe {
        let p = b.ptr.wrapping_byte_add(8);
        l.copy(a.ptr, input.as_ptr() as _, 32, None).unwrap();
        x.argmax_f32(&l, a.ptr as _, b.ptr as _, p as _, 2, 4)
            .unwrap();
        l.copy(ids.as_mut_ptr() as _, b.ptr, 8, None).unwrap();
        l.copy(values.as_mut_ptr() as _, p, 8, None).unwrap();
    }
    l.sync().unwrap();
    assert_eq!(values, [f32::INFINITY, 2.]);
    assert_eq!(ids, [2, 1]);
}
