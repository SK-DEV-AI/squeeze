use squeeze::gguf::Model;
use std::io::Write;

// squeeze is a binary crate; tests link via the lib path below (see src/lib.rs).
fn build_synthetic() -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();
    let s = |b: &mut Vec<u8>, v: &str| {
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
    };
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
    b.extend_from_slice(&4u64.to_le_bytes()); // kv_count
    // general.alignment = 32 (u32)
    s(&mut b, "general.alignment"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&32u32.to_le_bytes());
    // general.architecture = "qwen2" (string)
    s(&mut b, "general.architecture"); b.extend_from_slice(&8u32.to_le_bytes()); s(&mut b, "qwen2");
    // qwen2.context_length = 32768 (u64)
    s(&mut b, "qwen2.context_length"); b.extend_from_slice(&10u32.to_le_bytes()); b.extend_from_slice(&32768u64.to_le_bytes());
    // tokenizer.ggml.tokens = ["<unk>", "hello"] (array of string)
    s(&mut b, "tokenizer.ggml.tokens"); b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes()); b.extend_from_slice(&2u64.to_le_bytes());
    s(&mut b, "<unk>"); s(&mut b, "hello");
    // tensor infos
    s(&mut b, "token_embd.weight"); b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes()); b.extend_from_slice(&2u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // f32
    b.extend_from_slice(&0u64.to_le_bytes()); // rel offset 0
    s(&mut b, "blk.0.attn_q.weight"); b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&32u64.to_le_bytes()); b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes()); // q8_0
    b.extend_from_slice(&32u64.to_le_bytes()); // rel offset 32 (embd data = 8 f32 = 32 B)
    // pad to alignment 32 (data_start relative to file start)
    while b.len() % 32 != 0 { b.push(0); }
    // token_embd data: 8 f32
    for i in 0..8 { b.extend_from_slice(&(i as f32).to_le_bytes()); }
    // blk.0.attn_q data: 1 block q8_0 = half(2) + 32 int8 = 34 bytes
    b.extend_from_slice(&1u16.to_le_bytes());
    for i in 0..32 { b.push(i as u8); }
    b
}

#[test]
fn parses_synthetic_gguf() {
    let path = std::env::temp_dir().join("squeeze-synthetic-test.gguf");
    {
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&build_synthetic()).unwrap();
    }
    let m = Model::open(&path).unwrap();
    assert_eq!(m.version, 3);
    assert_eq!(m.alignment, 32);
    assert_eq!(m.get_str("general.architecture"), Some("qwen2"));
    assert_eq!(m.get_u64("qwen2.context_length"), Some(32768));
    let toks = m.string_array("tokenizer.ggml.tokens").unwrap();
    assert_eq!(toks.len(), 2);
    assert_eq!(toks[1], b"hello");
    let embd = m.tensor("token_embd.weight").unwrap();
    assert_eq!(embd.size_bytes, 32);
    let q = m.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(q.type_name(), "q8_0");
    assert_eq!(q.size_bytes, 34);
    assert_eq!(q.offset % 32, 0);
    assert_eq!(m.tensor_bytes(q).len(), 34);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rejects_truncated() {
    let path = std::env::temp_dir().join("squeeze-truncated-test.gguf");
    std::fs::write(&path, b"GGUF\x03").unwrap();
    assert!(Model::open(&path).is_err());
    let _ = std::fs::remove_file(&path);
}
