//! Mini-Jinja renderer for GGUF chat templates (subset covering real-world
//! templates, llama.cpp/minja-style): {{ expr }}, {% if/elif/else %},
//! {% for x in y %}, {% set %}, whitespace trim {{- -}}, loop.first/index0/
//! index/last, `is defined`, |tojson filter, ==/!=/and/or/not, +,- arithmetic.
//! Unknown constructs error loudly instead of rendering wrong prompts.

use crate::json::Json;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    U, // undefined (distinct from JSON null: Jinja `is none` is false for undefined)
    Null,
    B(bool),
    I(i64),
    F(f64),
    S(String),
    Arr(Vec<Val>),
    Obj(Vec<(String, Val)>),
}

impl Val {
    pub fn from_json(j: &Json) -> Val {
        match j {
            Json::Null => Val::Null,
            Json::Bool(b) => Val::B(*b),
            Json::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 && *n >= i64::MIN as f64 && *n <= i64::MAX as f64 {
                    Val::I(*n as i64)
                } else {
                    Val::F(*n)
                }
            }
            Json::Str(s) => Val::S(s.clone()),
            Json::Arr(a) => Val::Arr(a.iter().map(Val::from_json).collect()),
            Json::Obj(m) => Val::Obj(m.iter().map(|(k, v)| (k.clone(), Val::from_json(v))).collect()),
        }
    }
    pub fn to_json(&self) -> Json {
        match self {
            Val::U | Val::Null => Json::Null,
            Val::B(b) => Json::Bool(*b),
            Val::I(i) => Json::Num(*i as f64),
            Val::F(f) => Json::Num(*f),
            Val::S(s) => Json::Str(s.clone()),
            Val::Arr(a) => Json::Arr(a.iter().map(Val::to_json).collect()),
            Val::Obj(m) => Json::Obj(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
        }
    }
    fn truthy(&self) -> bool {
        match self {
            Val::U | Val::Null => false,
            Val::B(b) => *b,
            Val::I(i) => *i != 0,
            Val::F(f) => *f != 0.0,
            Val::S(s) => !s.is_empty(),
            Val::Arr(a) => !a.is_empty(),
            Val::Obj(o) => !o.is_empty(),
        }
    }
    fn as_num(&self) -> Option<f64> {
        match self {
            Val::I(i) => Some(*i as f64),
            Val::F(f) => Some(*f),
            _ => None,
        }
    }
    fn field(&self, key: &str) -> Val {
        match self {
            Val::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()).unwrap_or(Val::U),
            _ => Val::U,
        }
    }
    fn index(&self, idx: &Val) -> Val {
        match (self, idx) {
            (Val::Arr(a), Val::I(i)) => {
                let i = *i;
                if i >= 0 && (i as usize) < a.len() { a[i as usize].clone() } else { Val::U }
            }
            (Val::Obj(_), Val::S(k)) => self.field(k),
            _ => Val::U,
        }
    }
    fn out_str(&self) -> String {
        match self {
            Val::U => String::new(),
            Val::Null => "None".into(),
            Val::B(b) => if *b { "True" } else { "False" }.into(),
            Val::I(i) => i.to_string(),
            Val::F(f) => {
                if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
            Val::S(s) => s.clone(),
            Val::Arr(_) | Val::Obj(_) => crate::json::stringify(&self.to_json()),
        }
    }
}

fn find_close(s: &str, close: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        let c = b[i];
        if let Some(q) = quote {
            if c == b'\\' { i += 2; continue; }
            if c == q { quote = None; }
            i += 1;
            continue;
        }
        if c == b'\'' || c == b'"' { quote = Some(c); i += 1; continue; }
        if s[i..].starts_with(close) { return Some(i); }
        i += 1;
    }
    None
}

// ---------------- template lexer (with whitespace trim) ----------------
#[derive(Debug, Clone)]
enum Tok { Text(String), Out(String), Stmt(String) }

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let mut toks = Vec::new();
    let mut rest = src;
    let mut trim_next_left = false;
    loop {
        let next_out = rest.find("{{");
        let next_stmt = rest.find("{%");
        let next_comment = rest.find("{#");
        // Comment tags {# ... #} (with optional - trims) are skipped whole,
        // even when their body contains {{ / {% sequences.
        if let Some(cpos) = next_comment.filter(|c| next_out.map(|a| *c < a).unwrap_or(true)
            && next_stmt.map(|b| *c < b).unwrap_or(true)) {
            let mut text = &rest[..cpos];
            if trim_next_left { text = text.trim_start(); }
            let after_open = &rest[cpos + 2..];
            let trim_left_c = after_open.starts_with('-');
            let content_start = if trim_left_c { &after_open[1..] } else { after_open };
            let Some(cend) = content_start.find("#}") else { return Err("unclosed comment".into()) };
            let inner = &content_start[..cend];
            let trim_right_c = inner.ends_with('-');
            if trim_left_c { text = text.trim_end(); }
            if !text.is_empty() { toks.push(Tok::Text(text.to_string())); }
            trim_next_left = trim_right_c;
            rest = &content_start[cend + 2..];
            continue;
        }
        let (pos, is_out) = match (next_out, next_stmt) {
            (Some(a), Some(b)) => if a < b { (a, true) } else { (b, false) },
            (Some(a), None) => (a, true),
            (None, Some(b)) => (b, false),
            (None, None) => {
                let text = if trim_next_left { rest.trim_start().to_string() } else { rest.to_string() };
                if !text.is_empty() { toks.push(Tok::Text(text)); }
                break;
            }
        };
        let mut text = &rest[..pos];
        if trim_next_left { text = text.trim_start(); }
        let tag_open_len = 2;
        let after_open = &rest[pos + tag_open_len..];
        let trim_left = after_open.starts_with('-');
        let content_start = if trim_left { &after_open[1..] } else { after_open };
        let close = if is_out { "}}" } else { "%}" };
        // Find close delimiter outside string literals (templates embed
        // literal "}}" inside quoted JSON examples).
        let Some(close_pos) = find_close(content_start, close) else { return Err("unclosed tag".into()) };
        let mut inner = &content_start[..close_pos];
        let trim_right = inner.ends_with('-');
        if trim_right { inner = &inner[..inner.len() - 1]; }
        if trim_left {
            text = text.trim_end();
        }
        if !text.is_empty() { toks.push(Tok::Text(text.to_string())); }
        toks.push(if is_out { Tok::Out(inner.trim().to_string()) } else { Tok::Stmt(inner.trim().to_string()) });
        trim_next_left = trim_right;
        rest = &content_start[close_pos + close.len()..];
    }
    Ok(toks)
}

// ---------------- AST + parser ----------------
#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Out(Expr),
    If(Vec<(Expr, Vec<Node>)>, Option<Vec<Node>>),
    For(Vec<String>, Expr, Vec<Node>),
    Set(String, Expr),
    SetBlock(String, Vec<Node>),
    MacroDef(String, Vec<(String, Option<Expr>)>, Vec<Node>),
}

struct Parser { toks: Vec<Tok>, pos: usize }
impl Parser {
    fn parse_block(&mut self, stops: &[&str]) -> Result<(Vec<Node>, Option<String>), String> {
        let mut nodes = Vec::new();
        while self.pos < self.toks.len() {
            match self.toks[self.pos].clone() {
                Tok::Text(t) => { nodes.push(Node::Text(t)); self.pos += 1; }
                Tok::Out(e) => { nodes.push(Node::Out(parse_expr(&e)?)); self.pos += 1; }
                Tok::Stmt(s) => {
                    let kw = s.split_whitespace().next().unwrap_or("").to_string();
                    if stops.contains(&kw.as_str()) {
                        let s = s.clone();
                        return Ok((nodes, Some(s)));
                    }
                    self.pos += 1;
                    match kw.as_str() {
                        "if" => nodes.push(self.parse_if(&s)?),
                        "for" => nodes.push(self.parse_for(&s)?),
                        "set" => nodes.push(self.parse_set(&s)?),
                        "macro" => nodes.push(self.parse_macro(&s)?),
                        other => return Err(format!("unsupported statement: {other}")),
                    }
                }
            }
        }
        Ok((nodes, None))
    }
    fn parse_if(&mut self, first: &str) -> Result<Node, String> {
        let cond_src = first[2..].trim();
        let mut branches = Vec::new();
        let mut cond = parse_expr(cond_src)?;
        loop {
            let (body, stop) = self.parse_block(&["elif", "else", "endif"])?;
            branches.push((cond, body));
            let Some(stop) = stop else { return Err("if without endif".into()) };
            self.pos += 1; // consume stop stmt
            let kw = stop.split_whitespace().next().unwrap_or("");
            match kw {
                "elif" => { cond = parse_expr(stop[4..].trim())?; }
                "else" => {
                    let (else_body, stop2) = self.parse_block(&["endif"])?;
                    if stop2.is_none() { return Err("else without endif".into()); }
                    self.pos += 1;
                    return Ok(Node::If(branches, Some(else_body)));
                }
                "endif" => return Ok(Node::If(branches, None)),
                _ => unreachable!(),
            }
        }
    }
    fn parse_for(&mut self, s: &str) -> Result<Node, String> {
        // for <ident> in <expr>
        let rest = s[3..].trim();
        let Some((var, iter_src)) = rest.split_once(" in ") else { return Err(format!("bad for: {s}")) };
        let vars: Vec<String> = var.split(',').map(|v| v.trim().to_string()).collect();
        if vars.iter().any(|v| v.is_empty()) { return Err(format!("bad for: {s}")); }
        let iter = parse_expr(iter_src.trim())?;
        let (body, stop) = self.parse_block(&["endfor"])?;
        if stop.is_none() { return Err("for without endfor".into()); }
        self.pos += 1;
        Ok(Node::For(vars, iter, body))
    }
    fn parse_set(&mut self, s: &str) -> Result<Node, String> {
        let rest = s[3..].trim();
        match rest.split_once('=') {
            Some((name, expr)) => Ok(Node::Set(name.trim().to_string(), parse_expr(expr.trim())?)),
            None => {
                // Block assignment: {% set name %}...{% endset %}
                let name = rest.to_string();
                if name.is_empty() { return Err(format!("bad set: {s}")); }
                let (body, stop) = self.parse_block(&["endset"])?;
                if stop.is_none() { return Err("set block without endset".into()); }
                self.pos += 1;
                Ok(Node::SetBlock(name, body))
            }
        }
    }

    fn parse_macro(&mut self, s: &str) -> Result<Node, String> {
        // macro name(p1, p2=default, ...)
        let rest = s[5..].trim();
        let open = rest.find('(').ok_or_else(|| format!("bad macro: {s}"))?;
        let close = rest.rfind(')').ok_or_else(|| format!("bad macro: {s}"))?;
        let name = rest[..open].trim().to_string();
        if name.is_empty() { return Err(format!("bad macro: {s}")); }
        let params_src = rest[open + 1..close].trim();
        let mut params: Vec<(String, Option<Expr>)> = Vec::new();
        if !params_src.is_empty() {
            for part in split_top_level_commas(params_src) {
                let part = part.trim();
                if part.is_empty() { continue; }
                match part.split_once('=') {
                    Some((pn, default)) => params.push((pn.trim().to_string(), Some(parse_expr(default.trim())?))),
                    None => params.push((part.to_string(), None)),
                }
            }
        }
        let (body, stop) = self.parse_block(&["endmacro"])?;
        if stop.is_none() { return Err("macro without endmacro".into()); }
        self.pos += 1;
        Ok(Node::MacroDef(name, params, body))
    }
}

/// Split on commas not nested in (), [], {} or quotes (macro params,
/// filter args with list literals).
fn split_top_level_commas(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut cur = String::new();
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                cur.push(c);
                if c == '\\' {
                    if let Some(n) = chars.next() { cur.push(n); }
                } else if c == q { quote = None; }
            }
            None => match c {
                '\'' | '"' => { quote = Some(c); cur.push(c); }
                '(' | '[' | '{' => { depth += 1; cur.push(c); }
                ')' | ']' | '}' => { depth -= 1; cur.push(c); }
                ',' if depth == 0 => { out.push(std::mem::take(&mut cur)); }
                _ => cur.push(c),
            },
        }
    }
    out.push(cur);
    out
}

// ---------------- expressions ----------------
#[derive(Debug, Clone)]
enum Expr {
    Lit(Val),
    Var(String),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Bin(&'static str, Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Filter(Box<Expr>, String, Vec<(Option<String>, Expr)>),
    IsTest(Box<Expr>, &'static str, bool), // test name, negated?
    Call(String, Vec<(Option<String>, Expr)>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>), // value if cond else alt
    ListLit(Vec<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    Method(Box<Expr>, String, Vec<(Option<String>, Expr)>),
}

#[derive(Debug, Clone, PartialEq)]
enum ETok { Id(String), Str(String), Int(i64), Op(String) }

fn lex_expr(src: &str) -> Result<Vec<ETok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '\'' || c == '"' {
            let quote = c;
            i += 1;
            let mut s = String::new();
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                    match chars[i] {
                        'n' => s.push('\n'), 't' => s.push('\t'), 'r' => s.push('\r'),
                        '\\' => s.push('\\'), '\'' => s.push('\''), '"' => s.push('"'),
                        other => { s.push('\\'); s.push(other); }
                    }
                    i += 1;
                } else { s.push(chars[i]); i += 1; }
            }
            if i >= chars.len() { return Err("unterminated string in expr".into()); }
            i += 1;
            // Adjacent string literals concatenate (Jinja/Python style,
            // used by gemma4's raise_exception message).
            if let Some(ETok::Str(prev)) = out.last_mut() {
                prev.push_str(&s);
            } else {
                out.push(ETok::Str(s));
            }
            continue;
        }
        if c.is_ascii_digit() || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() && matches!(out.last(), None | Some(ETok::Op(_)))) {
            let start = i;
            if chars[i] == '-' { i += 1; }
            while i < chars.len() && chars[i].is_ascii_digit() { i += 1; }
            let n: i64 = chars[start..i].iter().collect::<String>().parse().map_err(|_| "bad int")?;
            out.push(ETok::Int(n));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') { i += 1; }
            out.push(ETok::Id(chars[start..i].iter().collect()));
            continue;
        }
        // operators (longest first)
        let two: String = chars[i..].iter().take(2).collect();
        if ["==", "!=", "<=", ">="].contains(&two.as_str()) {
            out.push(ETok::Op(two)); i += 2; continue;
        }
        out.push(ETok::Op(c.to_string()));
        i += 1;
    }
    Ok(out)
}

struct EP { toks: Vec<ETok>, pos: usize }
impl EP {
    fn peek(&self) -> Option<&ETok> { self.toks.get(self.pos) }
    fn next(&mut self) -> Option<ETok> { let t = self.toks.get(self.pos).cloned(); if t.is_some() { self.pos += 1; } t }
    fn eat_op(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(ETok::Op(o)) if o == op) { self.pos += 1; true } else { false }
    }
    fn eat_id(&mut self, id: &str) -> bool {
        if matches!(self.peek(), Some(ETok::Id(s)) if s == id) { self.pos += 1; true } else { false }
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_and()?;
        while self.eat_id("or") { let r = self.parse_and()?; l = Expr::Bin("or", Box::new(l), Box::new(r)); }
        Ok(l)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_not()?;
        while self.eat_id("and") { let r = self.parse_not()?; l = Expr::Bin("and", Box::new(l), Box::new(r)); }
        Ok(l)
    }
    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_id("not") { return Ok(Expr::Not(Box::new(self.parse_not()?))); }
        self.parse_cmp()
    }
    fn parse_cond(&mut self) -> Result<Expr, String> {
        let first = self.parse_or()?;
        if self.eat_id("if") {
            let cond = self.parse_or()?;
            let els = if self.eat_id("else") { Some(Box::new(self.parse_cond()?)) } else { None };
            return Ok(Expr::Cond(Box::new(first), Box::new(cond), els));
        }
        Ok(first)
    }
    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let l = self.parse_add()?;
        if self.eat_id("is") {
            let neg = self.eat_id("not");
            let test: &'static str = match self.next() {
                Some(ETok::Id(s)) => match s.as_str() {
                    "defined" => "defined", "undefined" => "undefined",
                    "none" => "none", "string" => "string",
                    "iterable" => "iterable", "sequence" => "sequence",
                    "mapping" => "mapping", "boolean" => "boolean",
                    "number" => "number", "false" => "false", "true" => "true",
                    other => return Err(format!("unsupported test: {other}")),
                },
                _ => return Err("expected test name after is".into()),
            };
            return Ok(Expr::IsTest(Box::new(l), test, neg));
        }
        if self.eat_id("in") {
            let r = self.parse_add()?;
            return Ok(Expr::Bin("in", Box::new(l), Box::new(r)));
        }
        // `x not in y` (Jinja negation of `in`)
        if matches!(self.peek(), Some(ETok::Id(s)) if s == "not")
            && matches!(self.toks.get(self.pos + 1), Some(ETok::Id(s)) if s == "in") {
            self.pos += 2;
            let r = self.parse_add()?;
            return Ok(Expr::Not(Box::new(Expr::Bin("in", Box::new(l), Box::new(r)))));
        }
        for op in ["==", "!=", "<=", ">=", "<", ">"] {
            if self.eat_op(op) {
                let r = self.parse_add()?;
                let boxed: &'static str = Box::leak(op.to_string().into_boxed_str());
                return Ok(Expr::Bin(boxed, Box::new(l), Box::new(r)));
            }
        }
        Ok(l)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_mul()?;
        loop {
            if self.eat_op("+") { let r = self.parse_mul()?; l = Expr::Bin("+", Box::new(l), Box::new(r)); }
            else if self.eat_op("-") { let r = self.parse_mul()?; l = Expr::Bin("-", Box::new(l), Box::new(r)); }
            else if self.eat_op("~") { let r = self.parse_mul()?; l = Expr::Bin("~", Box::new(l), Box::new(r)); }
            else { break; }
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_postfix()?;
        loop {
            if self.eat_op("*") { let r = self.parse_postfix()?; l = Expr::Bin("*", Box::new(l), Box::new(r)); }
            else if self.eat_op("/") { let r = self.parse_postfix()?; l = Expr::Bin("/", Box::new(l), Box::new(r)); }
            else if self.eat_op("%") { let r = self.parse_postfix()?; l = Expr::Bin("%", Box::new(l), Box::new(r)); }
            else { break; }
        }
        Ok(l)
    }
    fn parse_call_args(&mut self) -> Result<Vec<(Option<String>, Expr)>, String> {
        self.pos += 1; // consume (
        let mut args = Vec::new();
        if !self.eat_op(")") {
            loop {
                let kw = if matches!(self.peek(), Some(ETok::Id(_)))
                    && matches!(self.toks.get(self.pos + 1), Some(ETok::Op(o)) if o == "=") {
                    let k = match self.next() { Some(ETok::Id(s)) => s, _ => unreachable!() };
                    self.next(); // consume =
                    Some(k)
                } else { None };
                let v = self.parse_or()?;
                args.push((kw, v));
                if self.eat_op(",") { continue; }
                if self.eat_op(")") { break; }
                return Err(format!("expected , or ) in call at token {:?} (#{})", self.peek(), self.pos));
            }
        }
        Ok(args)
    }
    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            if self.eat_op(".") {
                match self.next() {
                    Some(ETok::Id(name)) => {
                        if matches!(self.peek(), Some(ETok::Op(o)) if o == "(") {
                            let args = self.parse_call_args()?;
                            e = Expr::Method(Box::new(e), name, args);
                        } else {
                            e = Expr::Attr(Box::new(e), name);
                        }
                    }
                    _ => return Err("expected attribute after .".into()),
                }
            } else if self.eat_op("[") {
                // index or slice [start?:end?(:step)?]
                let parse_part = |ep: &mut EP| -> Result<Option<Box<Expr>>, String> {
                    if matches!(ep.peek(), Some(ETok::Op(o)) if o == ":" || o == "]") {
                        Ok(None)
                    } else {
                        Ok(Some(Box::new(ep.parse_or()?)))
                    }
                };
                let first = parse_part(self)?;
                if self.eat_op(":") {
                    let end = parse_part(self)?;
                    let step = if self.eat_op(":") { parse_part(self)? } else { None };
                    if !self.eat_op("]") { return Err("expected ]".into()); }
                    e = Expr::Slice(Box::new(e), first, end, step);
                } else {
                    if !self.eat_op("]") { return Err("expected ]".into()); }
                    match first {
                        Some(f) => e = Expr::Index(Box::new(e), f),
                        None => return Err("empty subscript".into()),
                    }
                }
            } else if self.eat_op("|") {
                match self.next() {
                    Some(ETok::Id(f)) => {
                        let args = if matches!(self.peek(), Some(ETok::Op(o)) if o == "(") {
                            self.parse_call_args()?
                        } else { Vec::new() };
                        e = Expr::Filter(Box::new(e), f, args);
                    }
                    _ => return Err("expected filter after |".into()),
                }
            } else if matches!(self.peek(), Some(ETok::Op(o)) if o == "(") {
                let Expr::Var(name) = e else { return Err("call on non-name expression".into()) };
                let args = self.parse_call_args()?;
                e = Expr::Call(name, args);
            } else { break; }
        }
        Ok(e)
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(ETok::Str(s)) => Ok(Expr::Lit(Val::S(s))),
            Some(ETok::Int(n)) => Ok(Expr::Lit(Val::I(n))),
            Some(ETok::Id(id)) if id == "true" => Ok(Expr::Lit(Val::B(true))),
            Some(ETok::Id(id)) if id == "false" => Ok(Expr::Lit(Val::B(false))),
            Some(ETok::Id(id)) if id == "none" || id == "None" => Ok(Expr::Lit(Val::Null)),
            Some(ETok::Id(id)) => Ok(Expr::Var(id)),
            Some(ETok::Op(o)) if o == "(" => {
                let e = self.parse_cond()?;
                if !self.eat_op(")") { return Err("expected )".into()); }
                Ok(e)
            }
            Some(ETok::Op(o)) if o == "[" => {
                // list literal [a, b, ...]
                let mut elems = Vec::new();
                if !self.eat_op("]") {
                    loop {
                        elems.push(self.parse_cond()?);
                        if self.eat_op(",") { continue; }
                        if self.eat_op("]") { break; }
                        return Err("expected , or ] in list literal".into());
                    }
                }
                Ok(Expr::ListLit(elems))
            }
            t => Err(format!("unexpected token {t:?}")),
        }
    }
}

fn parse_expr(src: &str) -> Result<Expr, String> {
    let mut p = EP { toks: lex_expr(src)?, pos: 0 };
    let e = p.parse_cond()?;
    if p.pos != p.toks.len() { return Err(format!("trailing tokens in expr: {src}")) ; }
    Ok(e)
}

// ---------------- evaluation ----------------
struct Env {
    root: Val,
    scopes: Vec<HashMap<String, Val>>,
    macros: HashMap<String, (Vec<(String, Option<Expr>)>, Vec<Node>)>,
    macro_depth: usize,
}
impl Env {
    fn lookup(&self, name: &str) -> Val {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) { return v.clone(); }
        }
        self.root.field(name)
    }
    fn set_local(&mut self, name: &str, v: Val) {
        if let Some(sc) = self.scopes.last_mut() { sc.insert(name.to_string(), v); }
    }
    /// `{% set ns.field = v %}`: mutate the existing object where it lives
    /// (innermost scope containing it), so the change survives loop scopes —
    /// Jinja namespace() semantics.
    fn set_attr_path(&mut self, base: &str, path: &[&str], v: Val) {
        fn set_path(cur: &mut Val, path: &[&str], val: Val) {
            if path.is_empty() { *cur = val; return; }
            if !matches!(cur, Val::Obj(_)) { *cur = Val::Obj(Vec::new()); }
            if let Val::Obj(m) = cur {
                let first = path[0];
                if let Some(e) = m.iter_mut().find(|(k, _)| k == first) {
                    set_path(&mut e.1, &path[1..], val);
                } else {
                    let mut nv = Val::U;
                    set_path(&mut nv, &path[1..], val);
                    m.push((first.to_string(), nv));
                }
            }
        }
        for sc in self.scopes.iter_mut().rev() {
            if let Some(cur) = sc.get_mut(base) { set_path(cur, path, v); return; }
        }
        let mut root_val = self.root.field(base);
        set_path(&mut root_val, path, v);
        self.scopes[0].insert(base.to_string(), root_val);
    }
}

/// One-element filter application for `|map('name')` (no-arg filters only).
fn apply_simple_filter(name: &str, v: &Val) -> Result<Val, String> {
    Ok(match (name, v) {
        ("upper", Val::S(s)) => Val::S(s.to_uppercase()),
        ("lower", Val::S(s)) => Val::S(s.to_lowercase()),
        ("trim", Val::S(s)) => Val::S(s.trim().to_string()),
        ("string", _) => Val::S(v.out_str()),
        ("length", Val::Arr(a)) => Val::I(a.len() as i64),
        ("length", Val::S(s)) => Val::I(s.chars().count() as i64),
        ("first", Val::Arr(a)) => a.first().cloned().unwrap_or(Val::U),
        ("last", Val::Arr(a)) => a.last().cloned().unwrap_or(Val::U),
        _ => return Err(format!("unsupported map filter {name}")),
    })
}

/// Jinja2 `tojson` semantics: keys sorted, `, `/`: ` separators
/// (observed from jinja2's default dumps kwargs; HF-templates rely on it
/// for tool declarations).
fn tojson_str(v: &Val) -> String {
    match v {
        Val::U | Val::Null => "null".into(),
        Val::B(b) => b.to_string(),
        Val::I(i) => i.to_string(),
        Val::F(f) => {
            if f.is_finite() && f.fract() == 0.0 && f.abs() < 9e15 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        Val::S(s) => crate::json::escape(s),
        Val::Arr(a) => format!("[{}]", a.iter().map(tojson_str).collect::<Vec<_>>().join(", ")),
        Val::Obj(m) => {
            let mut fields: Vec<&(String, Val)> = m.iter().collect();
            fields.sort_by(|a, b| a.0.cmp(&b.0));
            format!("{{{}}}", fields.iter()
                .map(|(k, val)| format!("{}: {}", crate::json::escape(k), tojson_str(val)))
                .collect::<Vec<_>>().join(", "))
        }
    }
}

fn eval(e: &Expr, env: &mut Env) -> Result<Val, String> {
    Ok(match e {
        Expr::Lit(v) => v.clone(),
        Expr::Var(name) => env.lookup(name),
        Expr::Attr(base, key) => eval(base, env)?.field(key),
        Expr::Index(base, idx) => eval(base, env)?.index(&eval(idx, env)?),
        Expr::Filter(base, f, fargs) => {
            let v = eval(base, env)?;
            let mut pargs: Vec<Val> = Vec::new();
            let mut kwargs: Vec<(String, Val)> = Vec::new();
            for (k, a) in fargs {
                match k {
                    Some(k) => kwargs.push((k.clone(), eval(a, env)?)),
                    None => pargs.push(eval(a, env)?),
                }
            }
            let no_args = |n: &str| -> Result<(), String> {
                if pargs.is_empty() && kwargs.is_empty() { Ok(()) }
                else { Err(format!("filter {n} takes no arguments here")) }
            };
            match f.as_str() {
                "tojson" => { no_args(f)?; Val::S(tojson_str(&v)) }
                "safe" => { no_args(f)?; v }
                "string" => { no_args(f)?; Val::S(v.out_str()) }
                "trim" => { no_args(f)?; match &v {
                    Val::S(s) => Val::S(s.trim().to_string()),
                    _ => return Err("trim of unsupported value".into()),
                } }
                "upper" => { no_args(f)?; match &v {
                    Val::S(s) => Val::S(s.to_uppercase()),
                    _ => return Err("upper of unsupported value".into()),
                } }
                "lower" => { no_args(f)?; match &v {
                    Val::S(s) => Val::S(s.to_lowercase()),
                    _ => return Err("lower of unsupported value".into()),
                } }
                "length" => { no_args(f)?; match &v {
                    Val::Arr(a) => Val::I(a.len() as i64),
                    Val::S(s) => Val::I(s.chars().count() as i64),
                    Val::Obj(o) => Val::I(o.len() as i64),
                    _ => return Err("length of unsupported value".into()),
                } }
                "first" => { no_args(f)?; match &v {
                    Val::Arr(a) => a.first().cloned().unwrap_or(Val::U),
                    Val::S(s) => s.chars().next().map(|c| Val::S(c.to_string())).unwrap_or(Val::U),
                    _ => return Err("first of unsupported value".into()),
                } }
                "last" => { no_args(f)?; match &v {
                    Val::Arr(a) => a.last().cloned().unwrap_or(Val::U),
                    Val::S(s) => s.chars().last().map(|c| Val::S(c.to_string())).unwrap_or(Val::U),
                    _ => return Err("last of unsupported value".into()),
                } }
                "list" => { no_args(f)?; match &v {
                    Val::Arr(_) => v.clone(),
                    Val::S(s) => Val::Arr(s.chars().map(|c| Val::S(c.to_string())).collect()),
                    Val::Obj(o) => Val::Arr(o.iter().map(|(k, _)| Val::S(k.clone())).collect()),
                    _ => return Err("list of unsupported value".into()),
                } }
                "dictsort" => { no_args(f)?; match &v {
                    Val::Obj(o) => {
                        let mut pairs: Vec<Val> = o.iter()
                            .map(|(k, val)| Val::Arr(vec![Val::S(k.clone()), val.clone()])).collect();
                        let key_of = |p: &Val| match p {
                            Val::Arr(a) => a.first().map(|v| v.out_str().to_lowercase()).unwrap_or_default(),
                            _ => String::new(),
                        };
                        pairs.sort_by(|a, b| key_of(a).cmp(&key_of(b)));
                        Val::Arr(pairs)
                    }
                    _ => return Err("dictsort of unsupported value".into()),
                } }
                "items" => { no_args(f)?; match &v {
                    Val::Obj(o) => Val::Arr(o.iter()
                        .map(|(k, val)| Val::Arr(vec![Val::S(k.clone()), val.clone()])).collect()),
                    _ => return Err("items of unsupported value".into()),
                } }
                "default" => {
                    let dflt = pargs.first().cloned().unwrap_or(Val::S(String::new()));
                    let boolean = matches!(pargs.get(1), Some(Val::B(true)))
                        || kwargs.iter().any(|(k, val)| k == "boolean" && *val == Val::B(true));
                    if v == Val::U || (boolean && !v.truthy()) { dflt } else { v.clone() }
                }
                "map" => {
                    let items = match &v {
                        Val::Arr(a) => a.clone(),
                        _ => return Err("map of unsupported value".into()),
                    };
                    let attr = kwargs.iter().find(|(k, _)| k == "attribute").map(|(_, val)| val.clone());
                    let fname = if attr.is_none() {
                        match pargs.first() {
                            Some(Val::S(s)) => Some(s.clone()),
                            _ => None,
                        }
                    } else { None };
                    let mut out = Vec::with_capacity(items.len());
                    for it in &items {
                        if let Some(a) = &attr {
                            out.push(it.field(&a.out_str()));
                        } else if let Some(fn_) = &fname {
                            out.push(apply_simple_filter(fn_, it)?);
                        } else {
                            return Err("map: attribute= or filter name required".into());
                        }
                    }
                    Val::Arr(out)
                }
                other => return Err(format!("unsupported filter {other}")),
            }
        }
        Expr::Call(name, args) => {
            if name == "namespace" {
                let mut fields = Vec::new();
                for (k, v) in args {
                    match k {
                        Some(k) => fields.push((k.clone(), eval(v, env)?)),
                        None => return Err("namespace positional arg unsupported".into()),
                    }
                }
                Val::Obj(fields)
            } else if name == "raise_exception" {
                let msg = args.first().map(|(_, a)| eval(a, env).map(|v| v.out_str()))
                    .transpose()?.unwrap_or_else(|| "raise_exception".into());
                return Err(msg);
            } else if name == "range" {
                let mut nums: Vec<i64> = Vec::new();
                for (k, a) in args {
                    if k.is_some() { return Err("range kwargs unsupported".into()); }
                    match eval(a, env)? {
                        Val::I(n) => nums.push(n),
                        _ => return Err("range args must be integers".into()),
                    }
                }
                let (start, stop, step) = match nums.as_slice() {
                    [stop] => (0i64, *stop, 1i64),
                    [start, stop] => (*start, *stop, 1i64),
                    [start, stop, step] => (*start, *stop, *step),
                    _ => return Err("range takes 1..3 integer args".into()),
                };
                if step == 0 { return Err("range step cannot be zero".into()); }
                let mut out = Vec::new();
                let mut x = start;
                while (step > 0 && x < stop) || (step < 0 && x > stop) {
                    out.push(Val::I(x));
                    if out.len() > 1_000_000 { return Err("range too large".into()); }
                    x += step;
                }
                Val::Arr(out)
            } else if let Some((params, body)) = env.macros.get(name).cloned() {
                if env.macro_depth >= 32 { return Err(format!("macro recursion too deep at {name}")); }
                // Evaluate args in the caller env first.
                let mut pos_args: Vec<Val> = Vec::new();
                let mut kw_args: Vec<(String, Val)> = Vec::new();
                for (k, a) in args {
                    match k {
                        Some(k) => kw_args.push((k.clone(), eval(a, env)?)),
                        None => pos_args.push(eval(a, env)?),
                    }
                }
                let mut sc: HashMap<String, Val> = HashMap::new();
                for (i, (pname, default)) in params.iter().enumerate() {
                    let v = if let Some(v) = kw_args.iter().find(|(k, _)| k == pname).map(|(_, v)| v.clone()) {
                        v
                    } else if i < pos_args.len() {
                        pos_args[i].clone()
                    } else if let Some(d) = default {
                        eval(d, env)?
                    } else {
                        return Err(format!("macro {name}: missing argument {pname}"));
                    };
                    sc.insert(pname.clone(), v);
                }
                env.macro_depth += 1;
                env.scopes.push(sc);
                let mut buf = String::new();
                let r = render_nodes(&body, env, &mut buf);
                env.scopes.pop();
                env.macro_depth -= 1;
                r?;
                Val::S(buf)
            } else {
                return Err(format!("unsupported function {name}"));
            }
        }
        Expr::IsTest(base, test, neg) => {
            let v = eval(base, env)?;
            let r = match *test {
                "defined" => v != Val::U,
                "undefined" => v == Val::U,
                "none" => v == Val::Null,
                "iterable" => matches!(v, Val::Arr(_) | Val::Obj(_) | Val::S(_)),
                "sequence" => matches!(v, Val::Arr(_) | Val::Obj(_) | Val::S(_)),
                "mapping" => matches!(v, Val::Obj(_)),
                "boolean" => matches!(v, Val::B(_)),
                "string" => matches!(v, Val::S(_)),
                "number" => matches!(v, Val::I(_) | Val::F(_)),
                "false" => v == Val::B(false),
                "true" => v == Val::B(true),
                other => return Err(format!("unsupported test {other}")),
            };
            Val::B(if *neg { !r } else { r })
        }
        Expr::Cond(then_e, cond, else_e) => {
            if eval(cond, env)?.truthy() {
                eval(then_e, env)?
            } else {
                match else_e {
                    Some(e) => eval(e, env)?,
                    None => Val::U,
                }
            }
        }
        Expr::ListLit(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems { out.push(eval(e, env)?); }
            Val::Arr(out)
        }
        Expr::Slice(base, start_e, end_e, step_e) => {
            fn norm_fwd(v: &Val, len: i64) -> Result<i64, String> {
                match v {
                    Val::I(i) => Ok(if *i < 0 { (len + *i).max(0) } else { (*i).min(len) }),
                    _ => Err("slice index not a number".into()),
                }
            }
            fn norm_rev(v: &Val, len: i64) -> Result<i64, String> {
                // index for negative-step traversal: -1 => len-1, clamp [-1, len-1]
                match v {
                    Val::I(i) => Ok(if *i < 0 { (len + *i).max(-1) } else { (*i).min(len - 1) }),
                    _ => Err("slice index not a number".into()),
                }
            }
            let base_v = eval(base, env)?;
            let step: i64 = match step_e {
                Some(e) => match eval(e, env)? { Val::I(n) => n, _ => return Err("slice step not a number".into()) },
                None => 1,
            };
            if step == 0 { return Err("slice step cannot be zero".into()); }
            let start_raw = match start_e { Some(e) => Some(eval(e, env)?), None => None };
            let end_raw = match end_e { Some(e) => Some(eval(e, env)?), None => None };
            let collect_idx = |len: i64| -> Result<Vec<usize>, String> {
                let mut idxs = Vec::new();
                if step > 0 {
                    let a = match &start_raw { Some(v) => norm_fwd(v, len)?, None => 0 };
                    let b = match &end_raw { Some(v) => norm_fwd(v, len)?, None => len };
                    let mut x = a;
                    while x < b { idxs.push(x as usize); x += step; }
                } else {
                    let a = match &start_raw { Some(v) => norm_rev(v, len)?, None => len - 1 };
                    let b = match &end_raw { Some(v) => norm_rev(v, len)?, None => -1 };
                    let mut x = a;
                    while x > b { idxs.push(x as usize); x += step; }
                }
                Ok(idxs)
            };
            match &base_v {
                Val::S(s) => {
                    let chars: Vec<char> = s.chars().collect();
                    let idxs = collect_idx(chars.len() as i64)?;
                    Val::S(idxs.iter().map(|&i| chars[i]).collect())
                }
                Val::Arr(a0) => {
                    let idxs = collect_idx(a0.len() as i64)?;
                    Val::Arr(idxs.iter().map(|&i| a0[i].clone()).collect())
                }
                _ => return Err("slice of unsupported value".into()),
            }
        }
        Expr::Method(base, name, args) => {
            let v = eval(base, env)?;
            let mut pos_args: Vec<Val> = Vec::new();
            for (k, a) in args {
                if k.is_some() { return Err(format!("unsupported kwarg for method {name}")); }
                pos_args.push(eval(a, env)?);
            }
            match (&v, name.as_str()) {
                (Val::S(s), "split") => {
                    let sep = match pos_args.first() {
                        Some(Val::S(x)) if !x.is_empty() => x.clone(),
                        _ => return Err("split needs non-empty string separator".into()),
                    };
                    Val::Arr(s.split(&sep).map(|p| Val::S(p.to_string())).collect())
                }
                (Val::S(s), "lstrip") => {
                    let set: Vec<char> = match pos_args.first() {
                        Some(Val::S(x)) => x.chars().collect(),
                        None => vec![' ', '\t', '\n', '\r', '\x0b', '\x0c'],
                        _ => return Err("lstrip arg not a string".into()),
                    };
                    Val::S(s.trim_start_matches(|c: char| set.contains(&c)).to_string())
                }
                (Val::S(s), "rstrip") => {
                    let set: Vec<char> = match pos_args.first() {
                        Some(Val::S(x)) => x.chars().collect(),
                        None => vec![' ', '\t', '\n', '\r', '\x0b', '\x0c'],
                        _ => return Err("rstrip arg not a string".into()),
                    };
                    Val::S(s.trim_end_matches(|c: char| set.contains(&c)).to_string())
                }
                (Val::S(s), "strip") => {
                    let set: Vec<char> = match pos_args.first() {
                        Some(Val::S(x)) => x.chars().collect(),
                        None => vec![' ', '\t', '\n', '\r', '\x0b', '\x0c'],
                        _ => return Err("strip arg not a string".into()),
                    };
                    Val::S(s.trim_matches(|c: char| set.contains(&c)).to_string())
                }
                (Val::S(sep), "join") => {
                    match pos_args.first() {
                        Some(Val::Arr(items)) => {
                            Val::S(items.iter().map(|x| x.out_str()).collect::<Vec<_>>().join(sep))
                        }
                        _ => return Err("join needs an array argument".into()),
                    }
                }
                (Val::Obj(m), "get") => {
                    let key = match pos_args.first() {
                        Some(Val::S(x)) => x.clone(),
                        _ => return Err("get needs a string key".into()),
                    };
                    let dflt = pos_args.get(1).cloned().unwrap_or(Val::U);
                    m.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()).unwrap_or(dflt)
                }
                (Val::S(s), "startswith") => {
                    match pos_args.first() {
                        Some(Val::S(x)) => Val::B(s.starts_with(x.as_str())),
                        _ => return Err("startswith needs a string argument".into()),
                    }
                }
                (Val::S(s), "endswith") => {
                    match pos_args.first() {
                        Some(Val::S(x)) => Val::B(s.ends_with(x.as_str())),
                        _ => return Err("endswith needs a string argument".into()),
                    }
                }
                _ => return Err(format!("unsupported method {name}")),
            }
        }
        Expr::Not(inner) => Val::B(!eval(inner, env)?.truthy()),
        Expr::Bin(op, l, r) => {
            match *op {
                // Jinja/Python value semantics: `a or b` yields a if truthy
                // else b; `a and b` yields b if a is truthy else a.
                "and" => { let lv = eval(l, env)?; if lv.truthy() { eval(r, env)? } else { lv } }
                "or" => { let lv = eval(l, env)?; if lv.truthy() { lv } else { eval(r, env)? } }
                "==" => Val::B(eval(l, env)? == eval(r, env)?),
                "!=" => Val::B(eval(l, env)? != eval(r, env)?),
                "<" | ">" | "<=" | ">=" => {
                    let (a, b) = (eval(l, env)?, eval(r, env)?);
                    let cmp = |x: &Val, y: &Val| match (x, y) {
                        (Val::S(a), Val::S(b)) => Some(a.cmp(b)),
                        _ => match (x.as_num(), y.as_num()) {
                            (Some(a), Some(b)) => a.partial_cmp(&b),
                            _ => None,
                        },
                    };
                    match cmp(&a, &b) {
                        Some(std::cmp::Ordering::Less) => Val::B(*op == "<" || *op == "<="),
                        Some(std::cmp::Ordering::Equal) => Val::B(*op == "<=" || *op == ">="),
                        Some(std::cmp::Ordering::Greater) => Val::B(*op == ">" || *op == ">="),
                        None => Val::B(false),
                    }
                }
                "+" => {
                    let (a, b) = (eval(l, env)?, eval(r, env)?);
                    match (&a, &b) {
                        (Val::S(_), _) | (_, Val::S(_)) => Val::S(format!("{}{}", a.out_str(), b.out_str())),
                        (Val::I(x), Val::I(y)) => Val::I(x + y),
                        _ => match (a.as_num(), b.as_num()) {
                            (Some(x), Some(y)) => Val::F(x + y),
                            _ => Val::S(format!("{}{}", a.out_str(), b.out_str())),
                        },
                    }
                }
                "~" => Val::S(format!("{}{}", eval(l, env)?.out_str(), eval(r, env)?.out_str())),
                "-" | "*" | "/" | "%" => {
                    let (a, b) = (eval(l, env)?, eval(r, env)?);
                    match (&a, &b) {
                        (Val::I(x), Val::I(y)) => match *op {
                            "-" => Val::I(x - y),
                            "*" => Val::I(x * y),
                            "/" => if *y != 0 { Val::I(x / y) } else { Val::U },
                            _ => if *y != 0 { Val::I(x % y) } else { Val::U },
                        },
                        _ => match (a.as_num(), b.as_num()) {
                            (Some(x), Some(y)) => match *op {
                                "-" => Val::F(x - y),
                                "*" => Val::F(x * y),
                                "/" => if y != 0.0 { Val::F(x / y) } else { Val::U },
                                _ => if y != 0.0 { Val::F(x % y) } else { Val::U },
                            },
                            _ => Val::U,
                        },
                    }
                }
                "in" => {
                    let (a, b) = (eval(l, env)?, eval(r, env)?);
                    let found = match (&a, &b) {
                        (Val::S(needle), Val::S(hay)) => hay.contains(needle.as_str()),
                        (v, Val::Arr(items)) => items.contains(v),
                        (Val::S(k), Val::Obj(m)) => m.iter().any(|(key, _)| key == k),
                        _ => return Err("unsupported operands for in".into()),
                    };
                    Val::B(found)
                }
                other => return Err(format!("unsupported op {other}")),
            }
        }
    })
}

fn render_nodes(nodes: &[Node], env: &mut Env, out: &mut String) -> Result<(), String> {
    for n in nodes {
        match n {
            Node::Text(t) => out.push_str(t),
            Node::Out(e) => out.push_str(&eval(e, env)?.out_str()),
            Node::Set(name, e) => {
                let v = eval(e, env)?;
                match name.split_once('.') {
                    Some((base, rest)) => {
                        let path: Vec<&str> = rest.split('.').collect();
                        env.set_attr_path(base, &path, v);
                    }
                    None => env.set_local(name, v),
                }
            }
            Node::If(branches, else_body) => {
                let mut done = false;
                for (cond, body) in branches {
                    if eval(cond, env)?.truthy() {
                        render_nodes(body, env, out)?;
                        done = true;
                        break;
                    }
                }
                if !done {
                    if let Some(body) = else_body { render_nodes(body, env, out)?; }
                }
            }
            Node::MacroDef(name, params, body) => {
                env.macros.insert(name.clone(), (params.clone(), body.clone()));
            }
            Node::SetBlock(name, body) => {
                let mut buf = String::new();
                render_nodes(body, env, &mut buf)?;
                env.set_local(name, Val::S(buf));
            }
            Node::For(vars, iter_expr, body) => {
                let items = match eval(iter_expr, env)? {
                    Val::Arr(a) => a,
                    Val::U => Vec::new(),
                    _ => return Err("for over non-array".into()),
                };
                let len = items.len();
                for i in 0..len {
                    let item = items[i].clone();
                    let mut sc = HashMap::new();
                    if vars.len() == 1 {
                        sc.insert(vars[0].clone(), item);
                    } else {
                        match &item {
                            Val::Arr(parts) if parts.len() == vars.len() => {
                                for (vname, part) in vars.iter().zip(parts.iter()) {
                                    sc.insert(vname.clone(), part.clone());
                                }
                            }
                            _ => return Err(format!("for unpack: expected {}-element item", vars.len())),
                        }
                    }
                    sc.insert("loop".to_string(), Val::Obj(vec![
                        ("first".into(), Val::B(i == 0)),
                        ("last".into(), Val::B(i + 1 == len)),
                        ("index".into(), Val::I(i as i64 + 1)),
                        ("index0".into(), Val::I(i as i64)),
                        ("revindex".into(), Val::I((len - i) as i64)),
                        ("revindex0".into(), Val::I((len - i - 1) as i64)),
                        ("length".into(), Val::I(len as i64)),
                        ("previtem".into(), if i > 0 { items[i - 1].clone() } else { Val::U }),
                        ("nextitem".into(), if i + 1 < len { items[i + 1].clone() } else { Val::U }),
                    ]));
                    env.scopes.push(sc);
                    let r = render_nodes(body, env, out);
                    env.scopes.pop();
                    r?;
                }
            }
        }
    }
    Ok(())
}

pub fn render(template: &str, ctx: Val) -> Result<String, String> {
    let toks = lex(template)?;
    let mut p = Parser { toks, pos: 0 };
    let (nodes, stop) = p.parse_block(&[])?;
    if stop.is_some() { return Err("unexpected closing statement".into()); }
    let mut env = Env { root: ctx, scopes: vec![HashMap::new()], macros: HashMap::new(), macro_depth: 0 };
    let mut out = String::new();
    render_nodes(&nodes, &mut env, &mut out)?;
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub tool_calls: Option<Json>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
}

/// HF apply_chat_template parses string tool-call `arguments` JSON into
/// objects before rendering (templates iterate them with |items);
/// mirror that here so both sides render from the same context shape.
fn fix_tool_args(v: &mut Val) {
    fn fix_call(call: &mut Val) {
        if let Val::Obj(fields) = call {
            for (k, val) in fields.iter_mut() {
                if k == "arguments" {
                    if let Val::S(s) = val {
                        if let Ok(parsed) = crate::json::parse(s) {
                            *val = Val::from_json(&parsed);
                        }
                    }
                } else {
                    fix_call(val);
                }
            }
        } else if let Val::Arr(items) = call {
            for it in items.iter_mut() { fix_call(it); }
        }
    }
    fix_call(v);
}

pub fn build_context(messages: &[Message], tools: Option<&Json>, add_generation_prompt: bool) -> Val {
    let msgs: Vec<Val> = messages.iter().map(|m| {
        let mut fields = vec![
            ("role".to_string(), Val::S(m.role.clone())),
            ("content".to_string(), Val::S(m.content.clone())),
        ];
        if let Some(tc) = &m.tool_calls {
            let mut tcv = Val::from_json(tc);
            fix_tool_args(&mut tcv);
            fields.push(("tool_calls".to_string(), tcv));
        }
        if let Some(name) = &m.name {
            fields.push(("name".to_string(), Val::S(name.clone())));
        }
        if let Some(tcid) = &m.tool_call_id {
            fields.push(("tool_call_id".to_string(), Val::S(tcid.clone())));
        }
        Val::Obj(fields)
    }).collect();
    Val::Obj(vec![
        ("messages".to_string(), Val::Arr(msgs)),
        ("tools".to_string(), tools.map(Val::from_json).unwrap_or(Val::U)),
        ("add_generation_prompt".to_string(), Val::B(add_generation_prompt)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ctx(messages: Vec<Val>) -> Val {
        Val::Obj(vec![
            ("messages".into(), Val::Arr(messages)),
            ("tools".into(), Val::U),
            ("add_generation_prompt".into(), Val::B(true)),
        ])
    }
    fn msg(role: &str, content: &str) -> Val {
        Val::Obj(vec![("role".into(), Val::S(role.into())), ("content".into(), Val::S(content.into()))])
    }
    #[test]
    fn qwen_like_template() {
        let tpl = r##"{%- if messages[0]['role'] == 'system' %}
{{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
{%- else %}
{{- '<|im_start|>system\ndefault<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"##;
        let c = ctx(vec![msg("system", "Be brief."), msg("user", "Hi")]);
        let out = render(tpl, c).unwrap();
        assert_eq!(out, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }
    #[test]
    fn trim_and_filters() {
        let tpl = "a  \n  {{- 'x' -}}  \n  b {{ {\"k\": 1} | tojson }}";
        // object literal in expr is unsupported; use var instead:
        let tpl2 = "a  \n  {{- 'x' -}}  \n  b";
        assert_eq!(render(tpl2, ctx(vec![])).unwrap(), "axb");
        let _ = tpl;
        let c = Val::Obj(vec![("todo".into(), Val::Obj(vec![("name".into(), Val::S("f".into()))]))]);
        assert_eq!(render("{{ todo | tojson }}", c).unwrap(), "{\"name\": \"f\"}");
        assert_eq!(render("{% if missing is defined %}y{% else %}n{% endif %}", ctx(vec![])).unwrap(), "n");
    }
    #[test]
    fn namespace_length_setattr() {
        let tpl = "{% set ns = namespace(found=false, n=messages|length) %}{% for m in messages %}{% if m.role == 'user' %}{% set ns.found = true %}{% endif %}{% endfor %}{{ ns.n }}:{{ ns.found }}:{{ ns.missing }}";
        let out = render(tpl, ctx(vec![msg("user", "a"), msg("assistant", "b")])).unwrap();
        assert_eq!(out, "2:True:");
        // length filter on strings + arithmetic (Qwen3 template shape)
        let tpl2 = "{{ messages|length - 1 }}:{{ 'abcd'|length }}";
        assert_eq!(render(tpl2, ctx(vec![msg("user", "a")])).unwrap(), "0:4");
    }
    #[test]
    fn qwen3_template_constructs() {
        // cond-expr + is-none + slice + in + split/first/last/lstrip/rstrip/strip
        let c = ctx(vec![msg("user", "x")]);
        let tpl = "{% set s = '<think>\\nreason\\n</think>\\n\\nanswer' %}{% if '</think>' in s %}{{ (s.split('</think>')|last).lstrip('\\n') }}|{{ (s.split('</think>')|first).rstrip('\\n') }}{% endif %}{{ s[:7] }}{{ s[7:] }}{{ 'y' if missing is not none else 'n' }}{{ 'z' if missing is none }}";
        let out = render(tpl, c).unwrap();
        // Jinja semantics: undefined `is none` is false, `is not none` true.
        assert_eq!(out, "answer|<think>\nreason<think>\nreason\n</think>\n\nanswery", "got: {out}");
        // strip with arg + join
        let tpl2 = "{{ 'xxhixx'.strip('x') }}:{{ ','.join(words) }}";
        let c2 = Val::Obj(vec![("words".into(), Val::Arr(vec![Val::S("a".into()), Val::S("b".into())]))]);
        assert_eq!(render(tpl2, c2).unwrap(), "hi:a,b");
    }
    #[test]
    fn macros_comments_and_new_constructs() {
        // comment with fake tags inside must be skipped whole
        let tpl = "{# ignore {{ this }} and {% that %} #}A{% macro hi(name, punct='!') %}Hi {{ name }}{{ punct }}{% endmacro %}{{ hi('Bob') }} {{ hi('Ann', punct='?') }}";
        assert_eq!(render(tpl, ctx(vec![])).unwrap(), "AHi Bob! Hi Ann?");
        // block set captures rendered body
        let tpl2 = "{% set x %}a{{ 1 + 2 }}b{% endset %}[{{ x }}]";
        assert_eq!(render(tpl2, ctx(vec![])).unwrap(), "[a3b]");
        // tuple unpack + dictsort + items over an object context
        let c = Val::Obj(vec![("d".into(), Val::Obj(vec![
            ("b".into(), Val::I(2)), ("a".into(), Val::I(1))]))]);
        let tpl3 = "{% for k, v in d | dictsort %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d | items %}{{ k }}{% endfor %}";
        assert_eq!(render(tpl3, c.clone()).unwrap(), "a=1;b=2;|ba");
        // range + list literal + tilde concat + slice step
        let tpl4 = "{{ range(3) | length }}:{{ ['x', 'y'] | length }}:{{ 'a' ~ 1 ~ 'b' }}:{{ [1,2,3,4][::-1] | length }}:{{ [1,2,3,4][::2] | tojson }}";
        assert_eq!(render(tpl4, ctx(vec![])).unwrap(), "3:2:a1b:4:[1, 3]");
        // default filter + map upper + get/startswith/endswith
        let tpl5 = "{{ missing | default('dflt') }}:{{ ['a','b'] | map('upper') | tojson }}:{{ d.get('zz', 'fallback') }}:{{ 'hello'.startswith('he') }}:{{ 'hello'.endswith('lo') }}";
        assert_eq!(render(tpl5, c).unwrap(), "dflt:[\"A\", \"B\"]:fallback:True:True");
        // raise_exception is loud
        assert!(render("{{ raise_exception('boom') }}", ctx(vec![])).is_err());
        // new tests: mapping/boolean/sequence/undefined + loop.revindex/length
        let tpl6 = "{% if messages is sequence %}s{% endif %}{% if messages is mapping %}m{% endif %}{{ missing is undefined }}:{{ missing is none }}";
        assert_eq!(render(tpl6, ctx(vec![msg("user", "x")])).unwrap(), "sTrue:False");
        let tpl7 = "{% for m in messages %}{{ loop.revindex }}/{{ loop.length }};{% endfor %}";
        assert_eq!(render(tpl7, ctx(vec![msg("user", "a"), msg("user", "b")])).unwrap(), "2/2;1/2;");
    }
    #[test]
    fn loop_index0_access() {
        let tpl = "{% for m in messages %}[{{ loop.index0 }}:{{ m.role }}]{% if loop.last %}!{% endif %}{% endfor %}";
        let out = render(tpl, ctx(vec![msg("user", "a"), msg("assistant", "b")])).unwrap();
        assert_eq!(out, "[0:user][1:assistant]!");
    }
}
