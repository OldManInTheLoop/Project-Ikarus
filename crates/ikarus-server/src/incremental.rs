//! Publish only irreversible prefixes. The final parser remains authoritative
//! for ambiguous markup, invalid UTF-8, tool calls, and trailing whitespace.
use crate::nano::Mark;
use crate::template::ParsedCompletion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Reasoning,
    Text,
}

#[derive(Clone, Copy)]
enum Phase {
    Start(bool),
    Reasoning,
    AfterThink,
    Newline,
    Text,
    Deferred,
}

pub(crate) struct Preview {
    phase: Phase,
    pending: Vec<u8>,
    reasoning: String,
    text: String,
    whitespace: String,
    /// Text enthält Marker (Qwen). Bei Nano sind es eigene Token, die über `mark` kommen.
    tags: bool,
    pub(crate) gate: TextGate,
}

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
const TOOL: &str = "<tool_call>";

impl Preview {
    pub(crate) fn new(thinking: bool) -> Self {
        Self {
            phase: Phase::Start(thinking),
            pending: Vec::new(),
            reasoning: String::new(),
            text: String::new(),
            whitespace: String::new(),
            tags: true,
            gate: TextGate::new(&[]),
        }
    }

    pub(crate) fn nano() -> Self { Self { phase: Phase::Text, tags: false, ..Self::new(false) } }

    /// Steuertoken von Nano. Ein Werkzeugaufruf und ein zerrissenes Zeichen gehören dem Endparser.
    pub(crate) fn mark(&mut self, mark: Mark) {
        self.phase = match (self.phase, mark) {
            (Phase::Deferred, _) | (_, Mark::Call | Mark::Args) => Phase::Deferred,
            _ if !self.pending.is_empty() => Phase::Deferred,
            (_, Mark::Think) => Phase::Reasoning,
            (_, Mark::EndThink) => Phase::Text,
        };
    }

    /// A token may end inside a Unicode scalar or XML delimiter.
    pub(crate) fn push<E>(
        &mut self,
        bytes: &[u8],
        mut emit: impl FnMut(Part, &str) -> Result<(), E>,
    ) -> Result<(), E> {
        if matches!(self.phase, Phase::Deferred) {
            return Ok(());
        }
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => {
                self.phase = Phase::Deferred;
                return Ok(());
            }
        };
        let mut s = std::str::from_utf8(&self.pending[..valid]).unwrap();
        while !s.is_empty() {
            match self.phase {
                Phase::Start(thinking) => {
                    if OPEN.starts_with(s) && s != OPEN {
                        break;
                    }
                    if let Some(rest) = s.strip_prefix(OPEN) {
                        // With thinking disabled an unclosed explicit tag is
                        // plain content, but a later close reclassifies it.
                        if !thinking {
                            self.phase = Phase::Deferred;
                            break;
                        }
                        s = rest;
                    }
                    self.phase = if thinking {
                        Phase::Reasoning
                    } else {
                        Phase::AfterThink
                    };
                }
                Phase::AfterThink => {
                    if CLOSE.starts_with(s) && s != CLOSE {
                        break;
                    }
                    s = s.strip_prefix(CLOSE).unwrap_or(s);
                    self.phase = Phase::Newline;
                }
                Phase::Newline => {
                    s = s.strip_prefix('\n').unwrap_or(s);
                    self.phase = Phase::Text;
                }
                Phase::Reasoning | Phase::Text => {
                    let reasoning = matches!(self.phase, Phase::Reasoning);
                    if self.tags && reasoning && s.starts_with(CLOSE) {
                        s = &s[CLOSE.len()..];
                        self.phase = Phase::AfterThink;
                        continue;
                    }
                    if self.tags && s.starts_with(TOOL) {
                        self.phase = Phase::Deferred;
                        break;
                    }
                    if self.tags && (TOOL.starts_with(s) || (reasoning && CLOSE.starts_with(s))) {
                        break;
                    }
                    let end = s
                        .char_indices()
                        .skip(1)
                        .find(|&(_, c)| self.tags && c == '<')
                        .map_or(s.len(), |(i, _)| i);
                    let part = &s[..end];
                    s = &s[end..];
                    if reasoning {
                        emit(Part::Reasoning, part)?;
                        self.reasoning.push_str(part);
                    } else {
                        let safe;
                        let part = if self.gate.matcher.0.is_empty() {
                            part
                        } else {
                            safe = self.gate.feed(part);
                            &safe
                        };
                        let part = if self.text.is_empty() {
                            part.trim_start()
                        } else {
                            part
                        };
                        let visible = part.trim_end();
                        if !visible.is_empty() {
                            let start = self.text.len();
                            self.text.push_str(&self.whitespace);
                            self.whitespace.clear();
                            self.text.push_str(visible);
                            emit(Part::Text, &self.text[start..])?;
                        }
                        self.whitespace.push_str(&part[visible.len()..]);
                        if self.gate.hit.is_some() {
                            self.phase = Phase::Deferred;
                            break;
                        }
                    }
                }
                Phase::Deferred => break,
            }
        }
        self.pending.drain(..valid - s.len());
        Ok(())
    }

    pub(crate) fn remaining<'a>(&self, parsed: &'a ParsedCompletion) -> Option<(&'a str, &'a str)> {
        Some((
            parsed.reasoning.strip_prefix(&self.reasoning)?,
            parsed.content.strip_prefix(&self.text)?,
        ))
    }
}

/// Longest suffix that could still become a stop. Failure links keep a
/// repetitive partial delimiter linear in the input length.
pub(crate) struct Stops(Vec<(Vec<u32>, Vec<usize>, usize)>);
impl Stops {
    pub(crate) fn new(stops: &[Vec<u32>]) -> Self {
        Self(
            stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let mut fail = vec![0; s.len()];
                    for i in 1..s.len() {
                        let mut j = fail[i - 1];
                        while j > 0 && s[i] != s[j] {
                            j = fail[j - 1];
                        }
                        if s[i] == s[j] {
                            j += 1;
                        }
                        fail[i] = j;
                    }
                    (s.clone(), fail, 0)
                })
                .collect(),
        )
    }
    pub(crate) fn hold(&mut self, id: u32) -> usize {
        self.advance(id).0
    }
    fn advance(&mut self, id: u32) -> (usize, Option<usize>) {
        let mut hit = None;
        let mut longest = 0;
        let mut hold = 0;
        for (index, (s, fail, j)) in self.0.iter_mut().enumerate() {
            while *j > 0 && s[*j] != id {
                *j = fail[*j - 1];
            }
            if s[*j] == id {
                *j += 1;
            }
            hold = hold.max(*j);
            if *j == s.len() {
                if s.len() > longest {
                    longest = s.len();
                    hit = Some(index);
                }
                *j = fail[*j - 1];
            }
        }
        (hold, hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::parse_completion;

    #[test]
    fn stable_at_every_byte_boundary() {
        for raw in [
            " ö🧵 中\n\t   ok  ",
            "Hallo < <tool_call",
            "</think>\ntext",
            "<think>r</think></think>x",
            "<think>a",
            "test</think>\nvisible",
            "before<tool_call><function=x></function></tool_call> after",
            "r<tool_call>broken</think>x",
            "r</think>  hi  <tool_call>x",
            "r</think>  hi  <tool_call>bad</tool_call>\n",
            "a<<tool_call>b",
        ] {
            for thinking in [true, false] {
                for width in 1..=raw.len() {
                    let mut preview = Preview::new(thinking);
                    let mut parts = [String::new(), String::new()];
                    for bytes in raw.as_bytes().chunks(width) {
                        preview
                            .push(bytes, |kind, s| {
                                parts[kind as usize].push_str(s);
                                Ok::<_, ()>(())
                            })
                            .unwrap();
                    }
                    let parsed = parse_completion(raw, thinking);
                    let (r, c) = preview.remaining(&parsed).unwrap();
                    assert_eq!(parts[0].clone() + r, parsed.reasoning);
                    assert_eq!(parts[1].clone() + c, parsed.content);
                }
            }
        }
    }

    #[test]
    fn content_precedes_terminal_and_never_exposes_tool_xml() {
        let mut p = Preview::new(false);
        let mut text = String::new();
        for b in ["Hi 👋  ", " <to", "ol_call><function=test>"] {
            p.push(b.as_bytes(), |_, s| {
                text.push_str(s);
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(text, "Hi 👋");
        }
    }

    #[test]
    fn overlapping_stop_prefixes() {
        let seqs = vec![vec![1, 2, 1, 2, 3], vec![2, 1, 1], vec![9]];
        for bits in 0..1024 {
            let mut stops = Stops::new(&seqs);
            let mut h = Vec::new();
            for i in 0..10 {
                let id = 1 + ((bits >> i) & 1);
                h.push(id);
                let expected = seqs
                    .iter()
                    .flat_map(|s| (0..=s.len()).map(|i| &s[..i]))
                    .filter(|p| h.ends_with(p))
                    .map(<[_]>::len)
                    .max()
                    .unwrap();
                assert_eq!(stops.hold(id), expected);
            }
        }
    }
}

// First completed delimiter wins. For simultaneous endings use the longest.
// A withheld suffix starts at a UTF-8 boundary because patterns are valid strings.
pub(crate) struct TextGate {
    matcher: Stops,
    held: Vec<u8>,
    pub(crate) hit: Option<String>,
}
impl TextGate {
    pub(crate) fn new(patterns: &[String]) -> Self {
        let ids: Vec<_> = patterns
            .iter()
            .map(|s| s.bytes().map(u32::from).collect())
            .collect();
        Self {
            matcher: Stops::new(&ids),
            held: vec![],
            hit: None,
        }
    }
    pub(crate) fn feed(&mut self, part: &str) -> String {
        let mut hold = 0;
        for byte in part.bytes() {
            self.held.push(byte);
            let (n, hit) = self.matcher.advance(byte.into());
            hold = n;
            if let Some(i) = hit {
                let start = self.held.len() - self.matcher.0[i].0.len();
                self.hit = Some(String::from_utf8(self.held.split_off(start)).unwrap());
                hold = 0;
                break;
            }
        }
        let ready = self.held.len() - hold;
        if ready == 0 {
            return String::new();
        }
        String::from_utf8(self.held.drain(..ready).collect()).unwrap()
    }
}

#[test]
fn r3_every_byte_and_tool_boundaries() {
    use crate::template::parse_with_stops;
    let stops = vec!["👋中".into(), "中".into(), "ababac".into()];
    for (raw, text) in [
        ("Zürich 👋中文", "Zürich"),
        ("XabababacY", "Xab"),
        ("Xababa", "Xababa"),
    ] {
        let (parsed, _) = parse_with_stops(raw, false, &[], &stops);
        assert_eq!(parsed.content, text);
        let mut p = Preview::new(false);
        p.gate = TextGate::new(&stops);
        let mut seen = String::new();
        for byte in raw.bytes() {
            p.push(&[byte], |_, s| {
                seen.push_str(s);
                Ok::<_, ()>(())
            })
            .unwrap();
            assert!(text.starts_with(&seen));
        }
        seen.push_str(p.remaining(&parsed).unwrap().1);
        assert_eq!(seen, text);
    }
    let tool = "<tool_call>\n<function=read_file>\n<parameter=path>\nello\n</parameter>\n</function>\n</tool_call>";
    for (left, right, text, count) in [
        ("el", "lo", "ello", 1),
        ("Hello", "later", "H", 0),
        ("A", "Hello", "AH", 1),
    ] {
        let (p, _) = parse_with_stops(
            &format!("{left}{tool}{right}"),
            false,
            &[],
            &["ello".into()],
        );
        assert_eq!(p.content, text);
        assert_eq!(p.tool_calls.len(), count);
        if count == 1 {
            assert!(p.tool_calls[0].arguments_json().contains("ello"));
        }
    }
}
