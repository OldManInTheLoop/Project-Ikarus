pub static TRACE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
impl Engine<'_> {
    fn check_index(
        &self,
        lengths: &[usize],
        stride: usize,
        offset: usize,
        batch: bool,
    ) -> Result<(), E> {
        use std::io::Write;
        if TRACE_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let n = lengths.len();
        let groups = self
            .s
            .groups
            .get_at::<u32>(&self.l, offset * 512 * 4, n * 512);
        let counts = self.s.counts.get_at::<u32>(&self.l, offset * 4, n);
        let scores = self.s.iscores.get_at::<f32>(&self.l, 0, n * stride);
        let mut data = Vec::new();
        for (i, &len) in lengths.iter().enumerate() {
            if len <= 512 {
                continue;
            }
            assert_eq!(counts[i], 512);
            let ids = &groups[i * 512..i * 512 + 512];
            assert!(ids.iter().all(|&v| (v as usize) < len) && ids.windows(2).all(|p| p[0] < p[1]));
            data.extend_from_slice(&(len as u32).to_le_bytes());
            for id in ids {
                data.extend_from_slice(&id.to_le_bytes());
            }
            for s in &scores[i * stride..i * stride + len] {
                assert!(s.is_finite());
                data.extend_from_slice(&s.to_le_bytes());
            }
        }
        let path = if batch { "batch.bin" } else { "serial.bin" };
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .write_all(&data)?;
        Ok(())
    }
}
