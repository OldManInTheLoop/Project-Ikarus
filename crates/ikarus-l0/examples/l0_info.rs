fn main() {
    let d = ikarus_l0::Device::open(0xe223).unwrap();
    println!("{:?}", d.info);
    for g in &d.groups { println!("{g:?}"); }
    println!("Copy-Gruppe: {:?}", d.copy_group());
}
