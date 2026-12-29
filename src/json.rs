//! Minimal JSON parser/serializer (objects preserve insertion order).
//! Just enough for OpenAI-style request/response bodies: no external dep.

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self { Json::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self { Json::Str(s) => Some(s), _ => None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self { Json::Num(n) => Some(*n), _ => None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self { Json::Num(n) if *n >= 0.0 => Some(*n as u64), _ => None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self { Json::Bool(b) => Some(*b), _ => None }
    }
    pub fn as_arr(&self) -> Option<&Vec<Json>> {
        match self { Json::Arr(a) => Some(a), _ => None }
    }
}

struct P<'a> { b: &'a [u8], pos: usize }
impl<'a> P<'a> {
    fn ws(&mut self) { while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\n' | b'\r') { self.pos += 1; } }
    fn peek(&mut self) -> Option<u8> { self.ws(); self.b.get(self.pos).copied() }
    fn value(&mut self, depth: u32) -> Result<Json, String> {
        // Depth cap: server bodies and converter headers are untrusted;
        // unbounded recursion here is a stack-overflow abort (panic=abort
        // profile), not a recoverable error. Legit payloads nest shallowly.
        if depth > MAX_DEPTH { return Err("json nesting too deep".into()); }
        match self.peek().ok_or("eof")? {
            b'{' => {
                self.pos += 1;
                let mut obj = Vec::new();
                if self.peek() == Some(b'}') { self.pos += 1; return Ok(Json::Obj(obj)); }
                loop {
                    let key = match self.value(depth + 1)? { Json::Str(s) => s, _ => return Err("obj key not string".into()) };
                    if self.peek() != Some(b':') { return Err("expected :".into()); }
                    self.pos += 1;
                    let v = self.value(depth + 1)?;
                    obj.push((key, v));
                    match self.peek() {
                        Some(b',') => { self.pos += 1; }
                        Some(b'}') => { self.pos += 1; break; }
                        _ => return Err("expected , or }".into()),
                    }
                }
                Ok(Json::Obj(obj))
            }
            b'[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(b']') { self.pos += 1; return Ok(Json::Arr(arr)); }
                loop {
                    arr.push(self.value(depth + 1)?);
                    match self.peek() {
                        Some(b',') => { self.pos += 1; }
                        Some(b']') => { self.pos += 1; break; }
                        _ => return Err("expected , or ]".into()),
                    }
                }
                Ok(Json::Arr(arr))
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => { self.lit("true")?; Ok(Json::Bool(true)) }
            b'f' => { self.lit("false")?; Ok(Json::Bool(false)) }
            b'n' => { self.lit("null")?; Ok(Json::Null) }
            _ => {
                let start = self.pos;
                while self.pos < self.b.len() && matches!(self.b[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { self.pos += 1; }
                let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad num")?;
                s.parse::<f64>().map(Json::Num).map_err(|_| format!("bad num {s}"))
            }
        }
    }
    fn lit(&mut self, s: &str) -> Result<(), String> {
        if self.b[self.pos..].starts_with(s.as_bytes()) { self.pos += s.len(); Ok(()) }
        else { Err(format!("expected {s}")) }
    }
    fn string(&mut self) -> Result<String, String> {
        // assumes current char is '"'
        self.pos += 1;
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.pos).ok_or("unterminated string")?;
            self.pos += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.pos).ok_or("bad escape")?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push('"'), b'\\' => out.push('\\'), b'/' => out.push('/'),
                        b'n' => out.push('\n'), b't' => out.push('\t'), b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'), b'f' => out.push('\u{c}'),
                        b'u' => {
                            let hex = self.b.get(self.pos..self.pos + 4).ok_or("bad \\u")?;
                            let cp = u32::from_str_radix(std::str::from_utf8(hex).map_err(|_| "bad \\u")?, 16).map_err(|_| "bad \\u")?;
                            self.pos += 4;
                            if (0xd800..0xdc00).contains(&cp) {
                                // surrogate pair
                                if self.b.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                    self.pos += 2;
                                    let hex2 = self.b.get(self.pos..self.pos + 4).ok_or("bad \\u2")?;
                                    let lo = u32::from_str_radix(std::str::from_utf8(hex2).map_err(|_| "bad \\u2")?, 16).map_err(|_| "bad \\u2")?;
                                    self.pos += 4;
                                    let c = 0x10000 + ((cp - 0xd800) << 10) + (lo.wrapping_sub(0xdc00));
                                    out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                                } else { out.push('\u{fffd}'); }
                            } else {
                                out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err("bad escape".into()),
                    }
                }
                _ => {
                    // copy one UTF-8 char
                    let start = self.pos - 1;
                    let len = utf8_len(c);
                    let end = start + len;
                    match std::str::from_utf8(self.b.get(start..end).ok_or("bad utf8")?) {
                        Ok(s) => out.push_str(s),
                        Err(_) => out.push('\u{fffd}'),
                    }
                    self.pos = end;
                }
            }
        }
        Ok(out)
    }
}
fn utf8_len(b: u8) -> usize {
    if b < 0x80 { 1 } else if b >> 5 == 0b110 { 2 } else if b >> 4 == 0b1110 { 3 } else { 4 }
}

pub const MAX_DEPTH: u32 = 128;

pub fn parse(text: &str) -> Result<Json, String> {
    let mut p = P { b: text.as_bytes(), pos: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.pos != p.b.len() { return Err("trailing characters".into()); }
    Ok(v)
}

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn stringify(v: &Json) -> String {
    match v {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.is_finite() && n.abs() < 9e15 { format!("{}", *n as i64) }
            else { format!("{n}") }
        }
        Json::Str(s) => escape(s),
        Json::Arr(a) => format!("[{}]", a.iter().map(stringify).collect::<Vec<_>>().join(",")),
        Json::Obj(m) => format!("{{{}}}", m.iter()
            .map(|(k, v)| format!("{}:{}", escape(k), stringify(v))).collect::<Vec<_>>().join(",")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let s = r#"{"model":"qwen","messages":[{"role":"user","content":"hi \"there\"\n"}],"temperature":0.7,"stream":true}"#;
        let v = parse(s).unwrap();
        assert_eq!(v.get("messages").and_then(|m| m.as_arr()).unwrap()[0].get("content").unwrap().as_str(), Some("hi \"there\"\n"));
        assert_eq!(v.get("temperature").unwrap().as_f64(), Some(0.7));
        assert_eq!(v.get("stream").unwrap().as_bool(), Some(true));
        let _ = stringify(&v);
    }
    #[test]
    fn depth_cap_rejects_deep_nesting() {
        // 10k-deep nesting must Err cleanly, never overflow the stack
        // (panic=abort profile: a crash here would kill the server).
        let deep = "[".repeat(10_000) + &"]".repeat(10_000);
        assert!(parse(&deep).is_err());
        let deep_obj = "{\"a\":".repeat(500) + "1" + &"}".repeat(500);
        assert!(parse(&deep_obj).is_err());
        // Legit shallow nesting (chat bodies nest ~5) still parses.
        let ok = "[".repeat(64) + &"]".repeat(64);
        assert!(parse(&ok).is_ok());
        assert!(parse(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#).is_ok());
    }
    #[test]
    fn unicode_escape() {
        assert_eq!(parse(r#""A""#).unwrap().as_str(), Some("A"));
        assert_eq!(parse("\"é\"").unwrap().as_str(), Some("é"));
    }
}
