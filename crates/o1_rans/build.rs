// Copyright 2026 BlindLabs
use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rt");
    let src = fs::read_to_string("src/lib.rt").expect("read src/lib.rt");
    let mut staged = String::with_capacity(src.len() + 16);
    for (idx, line) in src.split_inclusive('\n').enumerate() {
        if idx == 0 && line.starts_with("#![dialect(Rust)]") {
            staged.push_str("// ");
            staged.push_str(line);
        } else if let Some(rest) = line.strip_prefix("//!") {
            staged.push_str("//");
            staged.push_str(rest);
        } else {
            staged.push_str(line);
        }
    }
    let out = Path::new(&env::var_os("OUT_DIR").expect("OUT_DIR")).join("staged.rs");
    fs::write(out, staged).expect("write staged.rs");
}
