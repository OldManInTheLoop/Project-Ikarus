//! Run only on the explicitly reserved B70.
use ikarus_l0::{Device, prefix::Prefix};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let d = Device::open(0xe223)?;
    let list = d.compute_list(true)?;
    let chunk = 4096 * 528;
    let mut region = Prefix::new(&d, chunk * 64)?;
    let ptr = region.ptr();
    let mut host = d.alloc_host(chunk * 3, 64)?;
    for round in 1..=2 {
        for i in 0..3 {
            region.extend(chunk * (i + 1))?;
            assert_eq!(ptr, region.ptr());
            host.as_mut_slice()[i * chunk..(i + 1) * chunk].fill((i + round) as u8);
            unsafe {
                list.copy(
                    ptr.wrapping_byte_add(i * chunk),
                    host.ptr.wrapping_add(i * chunk).cast(),
                    chunk,
                    None,
                )?;
            }
            list.sync()?;
        }
        host.as_mut_slice().fill(0);
        unsafe {
            list.copy(host.ptr.cast(), ptr, chunk * 3, None)?;
        }
        list.sync()?;
        for i in 0..3 {
            assert!(
                host.as_slice()[i * chunk..(i + 1) * chunk]
                    .iter()
                    .all(|&v| v == (i + round) as u8)
            );
        }
        let full = region.mapped();
        unsafe {
            region.trim(chunk)?;
        }
        println!("round={round} mapped={full} retained={}", region.mapped());
        assert!(region.mapped() >= chunk && region.mapped() < full);
    }
    unsafe {
        d.free(host.ptr.cast())?;
    }
    Ok(())
}
