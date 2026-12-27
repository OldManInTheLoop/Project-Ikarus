"""Patch only the throwaway CPU harness produced by capture.sh."""
from pathlib import Path

def replace(file, old, new):
    p=Path(file)
    src=p.read_text()
    assert src.count(old)==1
    p.write_text(src.replace(old,new))

# FWHT on V only. Invert after dequantizing in the reference, before the gate.
replace('checks/forward.rs','        store.push(Token::encode(k, v).unwrap());','''
        let mut data=*v;
        if std::env::var("ABLATE").unwrap()=="vh" {
            for h in &mut data { had(h); }
        }
        store.push(Token::encode(k,&data).unwrap());''')
replace('checks/forward.rs','            forward::attention_cpu(row, &decoded)','''
            let mut decoded=decoded;
            if std::env::var("ABLATE").unwrap()=="vh" {
                for t in &mut decoded { had(&mut t[2]); had(&mut t[3]); }
            }
            forward::attention_cpu(row,&decoded)''')
replace('checks/forward.rs','fn main() {','''
fn had(a:&mut [f32;256]){
    for h in 0..8 {
        let half=1<<h;
        for pair in a.chunks_exact_mut(half*2){
            for j in 0..half{
                let (x,y)=(pair[j],pair[j+half]);
                pair[j]=x+y;
                pair[j+half]=x-y;
            }
        }
    }
    for v in a{*v*=0.0625;}
}
fn main() {''')
replace('checks/forward.rs','    let transform = LangfixTransform::new(&fix, &output.hidden).unwrap();','''
    let bytes:Vec<u8>=output.logits.iter().flat_map(|f|f.to_le_bytes()).collect();
    std::fs::write(std::env::var("LOGITS").unwrap(),bytes).unwrap();
    let transform = LangfixTransform::new(&fix, &output.hidden).unwrap();''')
replace('src/forward.rs','        let outputs = self.w.attention(&queries, &histories)?;','''
        let outputs = if std::env::var("ABLATE").unwrap()=="fp" {
            assert_eq!(first,0);
            assert!(queries.len()<=2048);
            let mut raw=Vec::new();
            let mut out=Vec::new();
            for r in 0..queries.len(){
                let k=keys[r].as_chunks::<256>().0;
                let v=values[r].as_chunks::<256>().0;
                raw.push([k[0],k[1],v[0],v[1]]);
                out.push(attention_cpu(&queries[r],&raw)?);
            }
            out
        }else{self.w.attention(&queries,&histories)?};''')
