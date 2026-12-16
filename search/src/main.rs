//! Numeric stdin/stdout protocol compatible with the original replay worker.
//! The process holds one dictionary. EOF completes a session. A malformed
//! request prints a diagnostic and terminates with exit code 1.

use std::io::{self, BufRead, Read, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

use lexis_search::{Algorithm, Boundary, Frame, Search};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn line(input: &mut impl BufRead, limit: u64) -> Result<Option<String>> {
    let mut row = String::new();
    if input.take(limit + 1).read_line(&mut row)? == 0 {
        return Ok(None);
    }
    if row.len() as u64 > limit {
        return Err("input line too long".into());
    }
    Ok(Some(row))
}

fn read_search(input: &mut impl BufRead, mode: Algorithm) -> Result<(Search, usize)> {
    let header = line(input, 128)?.ok_or("missing dictionary header")?;
    let fields = header.split_whitespace().collect::<Vec<_>>();
    let [n, width, blank] = fields[..] else {
        return Err("expected term count, vocabulary width and blank index".into());
    };
    let n: usize = n.parse()?;
    let width: usize = width.parse()?;
    let blank: usize = blank.parse()?;
    if !(1..=65536).contains(&n) {
        return Err("invalid dictionary size".into());
    }
    let mut terms = Vec::with_capacity(n);
    let mut remaining = 1_000_000;
    for _ in 0..n {
        let row = line(input, 8_000_000)?.ok_or("missing dictionary term")?;
        let mut term = Vec::new();
        for field in row.split_whitespace() {
            if remaining == 0 {
                return Err("dictionary too large".into());
            }
            remaining -= 1;
            term.push(field.parse()?);
        }
        terms.push(term);
    }
    Ok((Search::new(&terms, width, blank, mode)?, width))
}

fn read_frames(input: &mut impl BufRead, count: usize, width: usize) -> Result<Vec<Frame>> {
    if count > 1_000_000 || count > 16_000_000 / width {
        return Err("frame matrix too large".into());
    }
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let row = line(input, 32 + 48 * width as u64)?.ok_or("missing frame")?;
        let mut fields = row.split_whitespace();
        let index = fields.next().ok_or("missing frame index")?.parse()?;
        let scores = fields
            .take(width + 1)
            .map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        frames.push(Frame::new(index, scores)?);
    }
    Ok(frames)
}

fn replay(
    mode: Algorithm,
    stream: bool,
    mut input: impl BufRead,
    mut out: impl Write,
) -> Result<()> {
    let (mut search, width) = read_search(&mut input, mode)?;
    writeln!(out, "{} {}", search.prefix_count(), search.owned_bytes())?;
    out.flush()?;
    while let Some(header) = line(&mut input, 128)? {
        let (boundary, count) = if stream {
            if header.trim() == "clear" {
                search.clear();
                writeln!(out, "ok")?;
                out.flush()?;
                continue;
            }
            let (action, count) = header.trim().split_once(' ').ok_or("missing chunk count")?;
            let count: usize = count.parse()?;
            if count > 4096 {
                return Err("invalid chunk size".into());
            }
            let boundary = match action {
                "carry" => Boundary::Carry,
                "cut" => Boundary::Cut,
                _ => return Err("invalid stream command".into()),
            };
            (boundary, count)
        } else {
            (Boundary::Clip, header.trim().parse()?)
        };
        let frames = read_frames(&mut input, count, width)?;
        let start = Instant::now();
        search.update(boundary, &frames)?;
        write!(out, "{}", start.elapsed().as_nanos())?;
        for hit in search.hits() {
            if let Some(hit) = hit {
                write!(out, " {} {} {} {}", hit.sum, hit.count, hit.start, hit.end)?;
            } else {
                write!(out, " 0 0 0 0")?;
            }
        }
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}

fn replay_bin(mode: Algorithm, mut input: impl BufRead, mut out: impl Write) -> Result<()> {
    let (mut search, width) = read_search(&mut input, mode)?;
    writeln!(out, "{} {}", search.prefix_count(), search.owned_bytes())?;
    out.flush()?;
    let n_terms = search.hits().len();
    let record_bytes = 4 + width * 8;
    let mut raw_buf = Vec::new();
    let mut indices_buf = Vec::new();
    let mut scores_buf = Vec::new();
    let mut out_buf = Vec::with_capacity(8 + n_terms * 20);
    loop {
        let mut opcode = [0u8; 1];
        match input.read_exact(&mut opcode) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(err) => return Err(err.into()),
        }
        match opcode[0] {
            b'C' => {
                search.clear();
                out.write_all(b"K")?;
                out.flush()?;
            }
            b'U' | b'X' => {
                let boundary = if opcode[0] == b'U' {
                    Boundary::Carry
                } else {
                    Boundary::Cut
                };
                let mut count_bytes = [0u8; 4];
                input.read_exact(&mut count_bytes)?;
                let count = usize::try_from(u32::from_le_bytes(count_bytes))?;
                if count > 4096 {
                    return Err("invalid chunk size".into());
                }
                if count > 16_000_000 / width {
                    return Err("frame matrix too large".into());
                }
                let total_bytes = count
                    .checked_mul(record_bytes)
                    .ok_or("frame block too large")?;
                raw_buf.resize(total_bytes, 0);
                input.read_exact(&mut raw_buf)?;
                indices_buf.clear();
                scores_buf.clear();
                indices_buf.reserve(count);
                scores_buf.reserve(count * width);
                for record in raw_buf.chunks_exact(record_bytes) {
                    let (idx_arr, score_bytes) = record
                        .split_first_chunk::<4>()
                        .ok_or("invalid frame record")?;
                    indices_buf.push(u32::from_le_bytes(*idx_arr));
                    for score_arr in score_bytes.as_chunks::<8>().0 {
                        scores_buf.push(f64::from_le_bytes(*score_arr));
                    }
                }
                let start = Instant::now();
                search.update_slice(boundary, &indices_buf, &scores_buf)?;
                let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                out_buf.clear();
                out_buf.extend_from_slice(&elapsed_ns.to_le_bytes());
                for hit in search.hits() {
                    if let Some(hit) = hit {
                        out_buf.extend_from_slice(&hit.sum.to_le_bytes());
                        out_buf.extend_from_slice(&hit.count.to_le_bytes());
                        out_buf.extend_from_slice(&hit.start.to_le_bytes());
                        out_buf.extend_from_slice(&hit.end.to_le_bytes());
                    } else {
                        out_buf.extend_from_slice(&0.0_f64.to_le_bytes());
                        out_buf.extend_from_slice(&0_u32.to_le_bytes());
                        out_buf.extend_from_slice(&0_u32.to_le_bytes());
                        out_buf.extend_from_slice(&0_u32.to_le_bytes());
                    }
                }
                out.write_all(&out_buf)?;
                out.flush()?;
            }
            _ => return Err("invalid stream opcode".into()),
        }
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(mode), None) = (args.next(), args.next()) else {
        return Err(
            "usage: lexis-search flat|trie|stream|stream-bin|POSITIVE_PREFIX_BUDGET".into(),
        );
    };
    let mode = mode.to_str().ok_or("invalid search mode")?;
    let algorithm = match mode {
        "trie" | "stream" | "stream-bin" => Algorithm::Exact,
        "flat" => Algorithm::Flat,
        other => Algorithm::Beam(other.parse::<NonZeroUsize>()?),
    };
    let stdin = io::stdin().lock();
    let stdout = io::BufWriter::new(io::stdout().lock());
    let result = if mode == "stream-bin" {
        replay_bin(algorithm, stdin, stdout)
    } else {
        replay(algorithm, mode == "stream", stdin, stdout)
    };
    if let Err(err) = &result
        && err
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
    {
        return Ok(());
    }
    result
}
