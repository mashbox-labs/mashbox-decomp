use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_fast-decomp")
}

fn build_minimal_vbios() -> Vec<u8> {
    let mut img = vec![0u8; 512];
    img[0..2].copy_from_slice(&[0x55, 0xAA]);
    img[2] = 1;
    img[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
    img[0x40..0x44].copy_from_slice(b"PCIR");
    img[0x44..0x46].copy_from_slice(&0x10DEu16.to_le_bytes());
    img[0x46..0x48].copy_from_slice(&0x2684u16.to_le_bytes());
    img[0x4a..0x4c].copy_from_slice(&24u16.to_le_bytes());
    img[0x50..0x52].copy_from_slice(&1u16.to_le_bytes());
    img[0x54] = 0x00;
    img[0x55] = 0x80; // last_image

    let bit = 0x100;
    img[bit..bit + 6].copy_from_slice(&[0xFF, 0xB8, b'B', b'I', b'T', 0x00]);
    img[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
    img[bit + 8] = 12;
    img[bit + 9] = 6;
    img[bit + 10] = 1;
    let sum: u8 = img[bit..bit + 11].iter().fold(0u8, |a, &b| a.wrapping_add(b));
    img[bit + 11] = 0u8.wrapping_sub(sum);
    // Token 'B' BIOSDATA at 0x140
    img[bit + 12] = 0x42;
    img[bit + 13] = 2;
    img[bit + 14..bit + 16].copy_from_slice(&8u16.to_le_bytes());
    img[bit + 16..bit + 18].copy_from_slice(&0x0140u16.to_le_bytes());
    img[0x140..0x145].copy_from_slice(&[0x00, 0x10, 0x04, 0x96, 0x02]); // 96.04.10.00.02
    img
}

#[test]
fn cli_container_diff_serve_and_mcp_e2e() {
    let dir = std::env::temp_dir().join(format!("fd_cli_diff_cont_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    // 1. Test `fast-decomp container` CLI + extraction
    let rom_path = dir.join("sample.rom");
    let extract_dir = dir.join("extracted");
    std::fs::write(&rom_path, build_minimal_vbios()).expect("write rom");

    let out = Command::new(bin())
        .args(["container", rom_path.to_str().unwrap(), "--json", "--extract", extract_dir.to_str().unwrap()])
        .output()
        .expect("run container");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"outer_format\": \"nvidia-vbios\""));
    assert!(stdout.contains("\"bios_version\": \"96.04.10.00.02\""));
    assert!(stdout.contains("\"extracted\""));

    // 2. Compile tiny v1 / v2 binaries and test CLI diff + serve + mcp
    let c1 = dir.join("a.c");
    let c2 = dir.join("b.c");
    let b1 = dir.join("a.bin");
    let b2 = dir.join("b.bin");
    std::fs::write(
        &c1,
        "#include <stdio.h>\n__attribute__((noinline)) int calc(int x) { return x ^ 0x1111; }\nint main(int argc, char **argv) { printf(\"%d %s\\n\", calc(argc), argv[0]); return 0; }\n",
    )
    .unwrap();
    std::fs::write(
        &c2,
        "#include <stdio.h>\n__attribute__((noinline)) int calc(int x) { return x ^ 0x2222; }\n__attribute__((noinline)) int extra(int x) { return x * 13; }\nint main(int argc, char **argv) { printf(\"%d %s\\n\", calc(argc) + extra(argc), argv[0]); return 0; }\n",
    )
    .unwrap();

    let ok1 = Command::new("cc").args(["-O2", "-o"]).arg(&b1).arg(&c1).status();
    let ok2 = Command::new("cc").args(["-O2", "-o"]).arg(&b2).arg(&c2).status();
    if matches!(ok1, Ok(s) if s.success()) && matches!(ok2, Ok(s) if s.success()) {
        // CLI diff summary
        let d_out = Command::new(bin())
            .args(["diff", b1.to_str().unwrap(), b2.to_str().unwrap(), "--json"])
            .output()
            .expect("run diff");
        assert!(d_out.status.success(), "stderr: {}", String::from_utf8_lossy(&d_out.stderr));
        let d_json = String::from_utf8_lossy(&d_out.stdout);
        assert!(d_json.contains("\"calc\""));
        assert!(d_json.contains("\"extra\""));

        // CLI diff --function
        let f_out = Command::new(bin())
            .args(["diff", b1.to_str().unwrap(), b2.to_str().unwrap(), "--function", "calc"])
            .output()
            .expect("run diff --function");
        assert!(f_out.status.success(), "stderr: {}", String::from_utf8_lossy(&f_out.stderr));
        let f_txt = String::from_utf8_lossy(&f_out.stdout);
        assert!(f_txt.contains("@@ "));

        // `serve` ops: diff (summary + function) + inspect_container
        let mut child = Command::new(bin())
            .args(["serve", b1.to_str().unwrap(), "--no-project"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn serve");
        {
            let stdin = child.stdin.as_mut().unwrap();
            writeln!(stdin, r#"{{"id":1,"op":"diff","other":"{}","only_changed":true}}"#, b2.display())
                .unwrap();
            writeln!(stdin, r#"{{"id":2,"op":"diff","other":"{}","function":"calc"}}"#, b2.display())
                .unwrap();
            writeln!(stdin, r#"{{"id":3,"op":"inspect_container","path":"{}"}}"#, rom_path.display())
                .unwrap();
        }
        let srv_out = child.wait_with_output().expect("wait serve");
        assert!(srv_out.status.success());
        let lines: Vec<&str> = std::str::from_utf8(&srv_out.stdout).unwrap().lines().collect();
        assert_eq!(lines.len(), 3, "serve output: {:?}", lines);
        assert!(lines[0].contains("\"ok\":true") && lines[0].contains("\"calc\""));
        assert!(lines[1].contains("\"ok\":true") && lines[1].contains("@@ "));
        assert!(lines[2].contains("\"ok\":true") && lines[2].contains("96.04.10.00.02"));

        // `mcp` tools/list exposes both `diff` and `inspect_container`
        let mut mcp = Command::new(bin())
            .args(["mcp", b1.to_str().unwrap(), "--no-project"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn mcp");
        {
            let stdin = mcp.stdin.as_mut().unwrap();
            writeln!(stdin, r#"{{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{{}}}}"#).unwrap();
        }
        let mcp_out = mcp.wait_with_output().expect("wait mcp");
        assert!(mcp_out.status.success());
        let mcp_txt = String::from_utf8_lossy(&mcp_out.stdout);
        assert!(mcp_txt.contains("\"name\":\"diff\""));
        assert!(mcp_txt.contains("\"name\":\"inspect_container\""));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
