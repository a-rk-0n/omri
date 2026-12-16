use std::env;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 || args[1] == "--help" || args[1] == "-h" {
        println!("omri v{} — OMRI (Open LLM MRI) Zero-Crate Model Header & Byte-Ledger Inspector", env!("CARGO_PKG_VERSION"));
        println!("Usage:");
        println!("  omri --self-test               Run deterministic continuation-state & header self-tests");
        println!("  omri --version                 Print exact version");
        println!("  omri inspect <model_file>      Inspect .safetensors or .arkhal header in O(1) RAM");
        return;
    }
    if args[1] == "--version" || args[1] == "-V" {
        println!("omri {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args[1] == "--self-test" {
        match omri::run_self_test() {
            Ok(()) => {
                println!(
                    "{{\"status\":\"OK\",\"tool\":\"omri\",\"version\":\"{}\",\"rwkv7_7b2_bf16_state_bytes\":17301504,\"rwkv7_7b2_q14_18_state_bytes\":35651584}}",
                    env!("CARGO_PKG_VERSION")
                );
                return;
            }
            Err(e) => {
                eprintln!("SELF-TEST FAILED: {}", e);
                process::exit(1);
            }
        }
    }
    let path_arg = if args[1] == "inspect" && args.len() >= 3 { &args[2] } else { &args[1] };
    match omri::inspect_model_file(Path::new(path_arg)) {
        Ok(s) => {
            println!(
                "{{\"format\":\"{}\",\"file_bytes\":{},\"header_bytes\":{},\"tensor_entries_detected\":{}}}",
                s.format, s.file_bytes, s.header_bytes, s.tensor_entries_detected
            );
        }
        Err(e) => {
            eprintln!("Error inspecting '{}': {}", path_arg, e);
            process::exit(1);
        }
    }
}
