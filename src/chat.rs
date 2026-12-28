//! Mini-Jinja renderer for GGUF chat templates (subset covering real-world
//! templates, llama.cpp/minja-style): {{ expr }}, {% if/elif/else %},
//! {% for x in y %}, {% set %}, whitespace trim {{- -}}, loop.first/index0/
//! index/last, `is defined`, |tojson filter, ==/!=/and/or/not, +,- arithmetic.
//! Unknown constructs error loudly instead of rendering wrong prompts.

use crate::json::Json;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    U, // undefined
    B(bool),
    I(i64),
    S(String),
    Arr(Vec<Val>),
    Obj(Vec<(String, Val)>),
}

impl Val {
    pub fn from_json(j: &Json) -> Val {
        match j {
            Json::Null => Val::U,
            Json::Bool(b) => Val::B(*b),
            Json::Num(n) => Val::I(*n as i64),
            Json::Str(s) => Val::S(s.clone()),
            Json::Arr(a) => Val::Arr(a.iter().map(Val::from_json).collect()),
            Json::Obj(m) => Val::Obj(m.iter().map(|(k, v)| (k.clone(), Val::from_json(v))).collect()),
        }
    }
    pub fn to_json(&self) -> Json {
        match self {
            Val::U => Json::Null,
            Val::B(b) => Json::Bool(*b),
            Val::I(i) => Json::Num(*i as f64),
            Val::S(s) => Json::Str(s.clone()),
            Val::Arr(a) => Json::Arr(a.iter().map(Val::to_json).collect()),
            Val::Obj(m) => Json::Obj(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
        }
    }
    fn truthy(&self) -> bool {
        match self {
            Val::U => false,
            Val::B(b) => *b,
            Val::I(i) => *i != 0,
            Val::S(s) => !s.is_empty(),
            Val::Arr(a) => !a.is_empty(),
            Val::Obj(o) => !o.is_empty(),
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
            Val::B(b) => if *b { "True" } else { "False" }.into(),
            Val::I(i) => i.to_string(),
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
#[derive(Debug)]
enum Node {
    Text(String),
    Out(Expr),
    If(Vec<(Expr, Vec<Node>)>, Option<Vec<Node>>),
    For(String, Expr, Vec<Node>),
    Set(String, Expr),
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
        let var = var.trim().to_string();
        let iter = parse_expr(iter_src.trim())?;
        let (body, stop) = self.parse_block(&["endfor"])?;
        if stop.is_none() { return Err("for without endfor".into()); }
        self.pos += 1;
        Ok(Node::For(var, iter, body))
    }
    fn parse_set(&mut self, s: &str) -> Result<Node, String> {
        let rest = s[3..].trim();
        let Some((name, expr)) = rest.split_once('=') else { return Err(format!("bad set: {s}")) };
        Ok(Node::Set(name.trim().to_string(), parse_expr(expr.trim())?))
    }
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
    Filter(Box<Expr>, String),
    IsTest(Box<Expr>, &'static str, bool), // test name, negated?
    Call(String, Vec<(Option<String>, Expr)>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>), // value if cond else alt
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>),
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
            out.push(ETok::Str(s));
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
                    "defined" => "defined", "none" => "none", "string" => "string",
                    "iterable" => "iterable",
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
                return Err("expected , or ) in call".into());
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
                if self.eat_op(":") {
                    let end = if matches!(self.peek(), Some(ETok::Op(o)) if o == "]") {
                        None
                    } else {
                        Some(Box::new(self.parse_or()?))
                    };
                    if self.eat_op(":") { return Err("slice step unsupported".into()); }
                    if !self.eat_op("]") { return Err("expected ]".into()); }
                    e = Expr::Slice(Box::new(e), None, end);
                } else {
                    let first = self.parse_or()?;
                    if self.eat_op(":") {
                        let end = if matches!(self.peek(), Some(ETok::Op(o)) if o == "]") {
                            None
                        } else {
                            Some(Box::new(self.parse_or()?))
                        };
                        if self.eat_op(":") { return Err("slice step unsupported".into()); }
                        if !self.eat_op("]") { return Err("expected ]".into()); }
                        e = Expr::Slice(Box::new(e), Some(Box::new(first)), end);
                    } else {
                        if !self.eat_op("]") { return Err("expected ]".into()); }
                        e = Expr::Index(Box::new(e), Box::new(first));
                    }
                }
            } else if self.eat_op("|") {
                match self.next() {
                    Some(ETok::Id(f)) => e = Expr::Filter(Box::new(e), f),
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
            Some(ETok::Id(id)) => Ok(Expr::Var(id)),
            Some(ETok::Op(o)) if o == "(" => {
                let e = self.parse_cond()?;
                if !self.eat_op(")") { return Err("expected )".into()); }
                Ok(e)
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

fn eval(e: &Expr, env: &Env) -> Result<Val, String> {
    Ok(match e {
        Expr::Lit(v) => v.clone(),
        Expr::Var(name) => env.lookup(name),
        Expr::Attr(base, key) => eval(base, env)?.field(key),
        Expr::Index(base, idx) => eval(base, env)?.index(&eval(idx, env)?),
        Expr::Filter(base, f) => {
            let v = eval(base, env)?;
            match f.as_str() {
                "tojson" => Val::S(crate::json::stringify(&v.to_json())),
                "trim" => match &v {
                    Val::S(s) => Val::S(s.trim().to_string()),
                    _ => return Err("trim of unsupported value".into()),
                },
                "length" => match &v {
                    Val::Arr(a) => Val::I(a.len() as i64),
                    Val::S(s) => Val::I(s.chars().count() as i64),
                    Val::Obj(o) => Val::I(o.len() as i64),
                    _ => return Err("length of unsupported value".into()),
                },
                "first" => match &v {
                    Val::Arr(a) => a.first().cloned().unwrap_or(Val::U),
                    Val::S(s) => s.chars().next().map(|c| Val::S(c.to_string())).unwrap_or(Val::U),
                    _ => return Err("first of unsupported value".into()),
                },
                "last" => match &v {
                    Val::Arr(a) => a.last().cloned().unwrap_or(Val::U),
                    Val::S(s) => s.chars().last().map(|c| Val::S(c.to_string())).unwrap_or(Val::U),
                    _ => return Err("last of unsupported value".into()),
                },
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
            } else {
                return Err(format!("unsupported function {name}"));
            }
        }
        Expr::IsTest(base, test, neg) => {
            let v = eval(base, env)?;
            let r = match *test {
                "defined" => v != Val::U,
                "none" => v == Val::U,
                "iterable" => matches!(v, Val::Arr(_) | Val::Obj(_)),
                "string" => matches!(v, Val::S(_)),
                "number" => matches!(v, Val::I(_)),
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
        Expr::Slice(base, start_e, end_e) => {
            fn norm_idx(v: &Val, len: i64) -> Result<i64, String> {
                match v {
                    Val::I(i) => Ok(if *i < 0 { (len + *i).max(0) } else { (*i).min(len) }),
                    _ => Err("slice index not a number".into()),
                }
            }
            let base_v = eval(base, env)?;
            let start_v = match start_e { Some(e) => eval(e, env)?, None => Val::I(0) };
            match &base_v {
                Val::S(s) => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as i64;
                    let a = norm_idx(&start_v, len)? as usize;
                    let b = match end_e {
                        Some(e) => norm_idx(&eval(e, env)?, len)? as usize,
                        None => chars.len(),
                    };
                    Val::S(chars[a.min(b)..b].iter().collect())
                }
                Val::Arr(a0) => {
                    let len = a0.len() as i64;
                    let a = norm_idx(&start_v, len)? as usize;
                    let b = match end_e {
                        Some(e) => norm_idx(&eval(e, env)?, len)? as usize,
                        None => a0.len(),
                    };
                    Val::Arr(a0[a.min(b)..b].to_vec())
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
                _ => return Err(format!("unsupported method {name}")),
            }
        }
        Expr::Not(inner) => Val::B(!eval(inner, env)?.truthy()),
        Expr::Bin(op, l, r) => {
            match *op {
                "and" => Val::B(eval(l, env)?.truthy() && eval(r, env)?.truthy()),
                "or" => Val::B(eval(l, env)?.truthy() || eval(r, env)?.truthy()),
                "==" => Val::B(eval(l, env)? == eval(r, env)?),
                "!=" => Val::B(eval(l, env)? != eval(r, env)?),
                "<" | ">" | "<=" | ">=" => {
                    let (a, b) = (eval(l, env)?, eval(r, env)?);
                    let cmp = |x: &Val, y: &Val| match (x, y) {
                        (Val::I(a), Val::I(b)) => Some(a.cmp(b)),
                        (Val::S(a), Val::S(b)) => Some(a.cmp(b)),
                        _ => None,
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
                        _ => Val::S(format!("{}{}", a.out_str(), b.out_str())),
                    }
                }
                "-" => match (eval(l, env)?, eval(r, env)?) {
                    (Val::I(x), Val::I(y)) => Val::I(x - y),
                    _ => Val::U,
                },
                "*" => match (eval(l, env)?, eval(r, env)?) {
                    (Val::I(x), Val::I(y)) => Val::I(x * y),
                    _ => Val::U,
                },
                "/" => match (eval(l, env)?, eval(r, env)?) {
                    (Val::I(x), Val::I(y)) if y != 0 => Val::I(x / y),
                    _ => Val::U,
                },
                "%" => match (eval(l, env)?, eval(r, env)?) {
                    (Val::I(x), Val::I(y)) if y != 0 => Val::I(x % y),
                    _ => Val::U,
                },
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
            Node::For(var, iter_expr, body) => {
                let items = match eval(iter_expr, env)? {
                    Val::Arr(a) => a,
                    Val::U => Vec::new(),
                    _ => return Err("for over non-array".into()),
                };
                let len = items.len();
                for (i, item) in items.into_iter().enumerate() {
                    let mut sc = HashMap::new();
                    sc.insert(var.clone(), item);
                    sc.insert("loop".to_string(), Val::Obj(vec![
                        ("first".into(), Val::B(i == 0)),
                        ("last".into(), Val::B(i + 1 == len)),
                        ("index".into(), Val::I(i as i64 + 1)),
                        ("index0".into(), Val::I(i as i64)),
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
    let mut env = Env { root: ctx, scopes: vec![HashMap::new()] };
    let mut out = String::new();
    render_nodes(&nodes, &mut env, &mut out)?;
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub tool_calls: Option<Json>,
}

pub fn build_context(messages: &[Message], tools: Option<&Json>, add_generation_prompt: bool) -> Val {
    let msgs: Vec<Val> = messages.iter().map(|m| {
        let mut fields = vec![
            ("role".to_string(), Val::S(m.role.clone())),
            ("content".to_string(), Val::S(m.content.clone())),
        ];
        if let Some(tc) = &m.tool_calls {
            fields.push(("tool_calls".to_string(), Val::from_json(tc)));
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
        assert_eq!(render("{{ todo | tojson }}", c).unwrap(), "{\"name\":\"f\"}");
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
        assert_eq!(out, "answer|<think>\nreason<think>\nreason\n</think>\n\nanswernz", "got: {out}");
        // strip with arg + join
        let tpl2 = "{{ 'xxhixx'.strip('x') }}:{{ ','.join(words) }}";
        let c2 = Val::Obj(vec![("words".into(), Val::Arr(vec![Val::S("a".into()), Val::S("b".into())]))]);
        assert_eq!(render(tpl2, c2).unwrap(), "hi:a,b");
    }
    #[test]
    fn loop_index0_access() {
        let tpl = "{% for m in messages %}[{{ loop.index0 }}:{{ m.role }}]{% if loop.last %}!{% endif %}{% endfor %}";
        let out = render(tpl, ctx(vec![msg("user", "a"), msg("assistant", "b")])).unwrap();
        assert_eq!(out, "[0:user][1:assistant]!");
    }
}
