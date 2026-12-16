//! Exercise the wire format used by the Python replay and streaming drivers.
#![cfg(test)]

use std::io::Write;
use std::process::{Command, Output, Stdio};

fn invoke_bytes(mode: &str, input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lexis-search"))
        .arg(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

fn invoke(mode: &str, input: &str) -> Output {
    invoke_bytes(mode, input.as_bytes())
}

fn bin_chunk(opcode: u8, frames: &[(u32, [f64; 3])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.push(opcode);
    bytes.extend_from_slice(&u32::try_from(frames.len()).unwrap().to_le_bytes());
    for &(idx, scores) in frames {
        bytes.extend_from_slice(&idx.to_le_bytes());
        for score in scores {
            bytes.extend_from_slice(&score.to_le_bytes());
        }
    }
    bytes
}

fn parse_bin_hits(bytes: &[u8], n_terms: usize) -> Vec<(f64, u32, u32, u32)> {
    assert_eq!(bytes.len(), 8 + 20 * n_terms);
    let _elapsed_ns = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    bytes[8..]
        .as_chunks::<20>()
        .0
        .iter()
        .map(|chunk| {
            let sum = f64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let count = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let start = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
            let end = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
            (sum, count, start, end)
        })
        .collect()
}

fn answers(mode: &str, input: &str) -> Vec<String> {
    let out = invoke(mode, input);
    assert!(out.status.success(), "{:?}", out.stderr);
    assert!(out.stderr.is_empty());
    let protocol = std::str::from_utf8(&out.stdout).unwrap();
    let mut lines = protocol.lines();
    let (nodes, bytes) = lines.next().unwrap().split_once(' ').unwrap();
    assert!(nodes.parse::<usize>().unwrap() > 0);
    assert!(bytes.parse::<usize>().unwrap() > 0);
    lines
        .map(|line| {
            if line == "ok" {
                return line.to_owned();
            }
            let (ns, result) = line.split_once(' ').unwrap();
            ns.parse::<u128>().unwrap();
            result.to_owned()
        })
        .collect()
}

#[test]
fn independent_clips_and_empty_input() {
    let input = "2 3 0\n1\n1 2\n2\n6 -5 -1 -6\n9 -4 -6 -2\n0\n";
    for mode in ["flat", "trie", "1"] {
        assert_eq!(
            answers(mode, input),
            ["-1 1 6 6 -3 2 6 9", "0 0 0 0 0 0 0 0"]
        );
    }
}

#[test]
fn streaming_cut_and_clear_control_retention() {
    let input = "2 3 0\n1\n1 2\ncarry 1\n6 -5 -1 -6\ncarry 1\n9 -4 -6 -2\nclear\ncarry 1\n6 -5 -1 -6\ncut 1\n9 -4 -6 -2\n";
    let partial = "-1 1 6 6 0 0 0 0";
    assert_eq!(
        answers("stream", input),
        [partial, "-1 1 6 6 -3 2 6 9", "ok", partial, partial]
    );
}

#[test]
fn bad_input_returns_a_diagnostic_instead_of_panicking() {
    let header = "1 3 0\n1 2\ncarry 1\n7 -3 -1 -8\n";
    for invalid in [
        "carry 1\n7 -1 -1 -1\n",
        "cut 1\n1 -1 -2 -3\n",
        "carry 1\n4294967295 0 0 0\n",
        "bad 1\n",
        "carry 4097\n",
    ] {
        rejected("stream", &format!("{header}{invalid}"));
    }
    for invalid in [
        "0 3 0\n",
        "1 3 0\n0\n",
        "1 3 0\n3\n",
        "1 3 0\n1\n1\n0 nan 0 0\n",
        "1 3 0\n1\n1\n0 0 0\n",
        "1 3 0\n1\n2\n1 0 0 0\n1 0 0 0\n",
        "1 3 0\n1\n1\n",
        "1 3 0\n1\n1000001\n",
    ] {
        rejected("trie", invalid);
    }
    rejected("0", "");
    rejected("unknown", "");
    let usage = Command::new(env!("CARGO_BIN_EXE_lexis-search"))
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(usage.status.code(), Some(1));
    assert!(
        std::str::from_utf8(&usage.stderr)
            .unwrap()
            .contains("usage: lexis-search")
    );
}

fn rejected(mode: &str, input: &str) {
    let output = invoke(mode, input);
    assert_eq!(output.status.code(), Some(1));
    assert!(!output.stderr.is_empty());
}

fn rejected_bytes(mode: &str, input: &[u8]) {
    let output = invoke_bytes(mode, input);
    assert_eq!(output.status.code(), Some(1));
    assert!(!output.stderr.is_empty());
}

#[test]
fn stream_bin_matches_stream_across_carry_cut_clear_and_empty_chunks() {
    let header = "2 3 0\n1\n1 2\n";
    let text_input = format!(
        "{header}\
         carry 1\n6 -5 -1 -6\n\
         carry 0\n\
         carry 1\n9 -4 -6 -2\n\
         clear\n\
         carry 1\n6 -5 -1 -6\n\
         cut 0\n\
         cut 1\n9 -4 -6 -2\n"
    );
    let text_answers = answers("stream", &text_input);

    let mut bin_input = header.as_bytes().to_vec();
    bin_input.extend_from_slice(&bin_chunk(b'U', &[(6, [-5., -1., -6.])]));
    bin_input.extend_from_slice(&bin_chunk(b'U', &[]));
    bin_input.extend_from_slice(&bin_chunk(b'U', &[(9, [-4., -6., -2.])]));
    bin_input.push(b'C');
    bin_input.extend_from_slice(&bin_chunk(b'U', &[(6, [-5., -1., -6.])]));
    bin_input.extend_from_slice(&bin_chunk(b'X', &[]));
    bin_input.extend_from_slice(&bin_chunk(b'X', &[(9, [-4., -6., -2.])]));

    let out = invoke_bytes("stream-bin", &bin_input);
    assert!(out.status.success(), "{:?}", out.stderr);
    assert!(out.stderr.is_empty());

    let nl = out.stdout.iter().position(|&b| b == b'\n').unwrap();
    let header_line = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    let (nodes, bytes) = header_line.split_once(' ').unwrap();
    assert!(nodes.parse::<usize>().unwrap() > 0);
    assert!(bytes.parse::<usize>().unwrap() > 0);

    let mut rest = &out.stdout[nl + 1..];
    let n_terms = 2;
    let rec_len = 8 + 20 * n_terms;
    let mut bin_answers = Vec::new();
    for expected in &text_answers {
        if expected == "ok" {
            assert_eq!(rest.first(), Some(&b'K'));
            rest = &rest[1..];
            bin_answers.push("ok".to_owned());
        } else {
            assert!(rest.len() >= rec_len);
            let hits = parse_bin_hits(&rest[..rec_len], n_terms);
            rest = &rest[rec_len..];
            let formatted = hits
                .iter()
                .map(|&(sum, count, start, end)| format!("{sum} {count} {start} {end}"))
                .collect::<Vec<_>>()
                .join(" ");
            bin_answers.push(formatted);
        }
    }
    assert!(rest.is_empty());
    assert_eq!(bin_answers, text_answers);
}

#[test]
fn stream_bin_rejects_malformed_opcodes_sizes_truncation_and_scores() {
    let header = b"1 3 0\n1 2\n";
    let seed = bin_chunk(b'U', &[(7, [-3., -1., -8.])]);

    // Invalid opcode
    let mut bad_opcode = header.to_vec();
    bad_opcode.push(b'Z');
    rejected_bytes("stream-bin", &bad_opcode);

    // Oversized chunk count (4097)
    let mut oversized = header.to_vec();
    oversized.push(b'U');
    oversized.extend_from_slice(&4097_u32.to_le_bytes());
    rejected_bytes("stream-bin", &oversized);

    // Product limit overflow (count * width > 16_000_000 even when count <= 4096)
    let mut wide_oversized = b"1 8000 0\n1 2\n".to_vec();
    wide_oversized.push(b'U');
    wide_oversized.extend_from_slice(&2001_u32.to_le_bytes());
    let wide_out = invoke_bytes("stream-bin", &wide_oversized);
    assert_eq!(wide_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&wide_out.stderr).contains("frame matrix too large"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&wide_out.stderr)
    );

    // Truncated count (only 2 bytes after opcode)
    let mut trunc_count = header.to_vec();
    trunc_count.extend_from_slice(&[b'U', 1, 0]);
    rejected_bytes("stream-bin", &trunc_count);

    // Truncated binary frame payload (count = 1, missing last 8 bytes of record)
    let mut trunc_frame = header.to_vec();
    let full = bin_chunk(b'U', &[(7, [-3., -1., -8.])]);
    trunc_frame.extend_from_slice(&full[..full.len() - 8]);
    rejected_bytes("stream-bin", &trunc_frame);

    // Non-finite score (NaN)
    let mut nan_score = header.to_vec();
    nan_score.extend_from_slice(&bin_chunk(b'U', &[(7, [f64::NAN, -1., -8.])]));
    rejected_bytes("stream-bin", &nan_score);

    // Positive score
    let mut pos_score = header.to_vec();
    pos_score.extend_from_slice(&bin_chunk(b'U', &[(7, [0.5, -1., -8.])]));
    rejected_bytes("stream-bin", &pos_score);

    // Overlapping frame index after valid chunk
    let mut overlap = header.to_vec();
    overlap.extend_from_slice(&seed);
    overlap.extend_from_slice(&bin_chunk(b'U', &[(7, [-1., -1., -1.])]));
    rejected_bytes("stream-bin", &overlap);

    // Exhausted frame index (u32::MAX)
    let mut exhausted = header.to_vec();
    exhausted.extend_from_slice(&bin_chunk(b'X', &[(u32::MAX, [0., 0., 0.])]));
    rejected_bytes("stream-bin", &exhausted);
}
