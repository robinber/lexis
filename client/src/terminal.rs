//! Terminal preview rendering and control-character sanitization for `lexis-cli`.

use std::fmt;
use std::io::{self, Write};

use unicode_width::UnicodeWidthChar;

const DEFAULT_TERMINAL_COLUMNS: usize = 80;

pub(crate) struct TerminalWriter<W: Write> {
    writer: W,
    is_terminal: bool,
    columns: usize,
    preview_open: bool,
}

impl<W: Write> TerminalWriter<W> {
    pub(crate) fn new(writer: W, is_terminal: bool, columns: usize) -> Self {
        Self {
            writer,
            is_terminal,
            columns,
            preview_open: false,
        }
    }

    pub(crate) fn render_partial(&mut self, kind: &str, displayed: &str) {
        if !self.is_terminal {
            return;
        }
        let marker = if kind == "review" {
            "Needs review"
        } else {
            "›"
        };
        // Terminal previews are best-effort; never panic if stderr is a closed pipe.
        if kind == "preview" {
            let budget = self.columns.saturating_sub(1).max(1);
            let line = format_preview_line(marker, displayed, budget);
            let _ = write!(self.writer, "\r\x1b[2K{line}");
            let _ = self.writer.flush();
            self.preview_open = true;
        } else {
            let sanitized = sanitize_terminal(displayed);
            let _ = writeln!(self.writer, "\r\x1b[2K{marker} {sanitized}");
            let _ = self.writer.flush();
            self.preview_open = false;
        }
    }

    pub(crate) fn clear_preview(&mut self) {
        if self.preview_open {
            // Best-effort cleanup so subsequent diagnostics, transcripts, or errors
            // start at column 0 without concatenating onto a live preview line.
            let _ = self.writer.write_all(b"\r\x1b[2K");
            let _ = self.writer.flush();
            self.preview_open = false;
        }
    }

    pub(crate) fn write_line(&mut self, args: fmt::Arguments<'_>) {
        self.clear_preview();
        // Best-effort diagnostic output; never panic if stderr is a closed pipe.
        let _ = writeln!(self.writer, "{args}");
        let _ = self.writer.flush();
    }
}

impl<W: Write> Drop for TerminalWriter<W> {
    fn drop(&mut self) {
        self.clear_preview();
    }
}

fn terminal_columns_from(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&cols| cols > 0)
        .unwrap_or(DEFAULT_TERMINAL_COLUMNS)
}

pub(crate) fn terminal_columns() -> usize {
    #[cfg(any(unix, windows))]
    if let Some((terminal_size::Width(cols), _)) = terminal_size::terminal_size_of(io::stderr())
        && cols > 0
    {
        return usize::from(cols);
    }
    terminal_columns_from(std::env::var("COLUMNS").ok().as_deref())
}

fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

pub(crate) fn contains_unsafe_terminal_char(text: &str) -> bool {
    text.chars()
        .any(|ch| ch.is_control() || is_bidi_control(ch))
}

fn sanitize_terminal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '\r' | '\n' | '\t' | '\u{2028}' | '\u{2029}') {
            out.push(' ');
        } else if !ch.is_control() && !is_bidi_control(ch) {
            out.push(ch);
        }
    }
    out
}

fn truncate_terminal_line(line: &str, max_columns: usize) -> String {
    if max_columns == 0 {
        return String::new();
    }
    let total_width: usize = line
        .chars()
        .map(|ch| UnicodeWidthChar::width(ch).unwrap_or(0))
        .sum();
    if total_width <= max_columns {
        return line.to_owned();
    }
    if max_columns == 1 {
        return "…".to_owned();
    }
    let limit = max_columns - 1;
    let mut width = 0_usize;
    let mut out = String::new();
    for ch in line.chars() {
        let ch_width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if width.saturating_add(ch_width) > limit {
            break;
        }
        width += ch_width;
        out.push(ch);
    }
    out.push('…');
    out
}

fn format_preview_line(marker: &str, text: &str, max_columns: usize) -> String {
    let full = format!("{marker} {}", sanitize_terminal(text));
    truncate_terminal_line(&full, max_columns)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn sanitize_terminal_preserves_french_quotes_and_neutralizes_controls() {
        let verbatim = r#"c'est "l'été"\test"#;
        assert_eq!(sanitize_terminal(verbatim), verbatim);
        assert_eq!(
            sanitize_terminal("avant\x1b[31mrouge\r\nmilieu\tfin\0"),
            "avant[31mrouge  milieu fin"
        );
        assert_eq!(sanitize_terminal("\x1b[31m\r\n\t\0"), "[31m   ");
    }

    #[test]
    fn sanitize_terminal_normalizes_unicode_separators_and_strips_bidi_controls() {
        assert_eq!(
            sanitize_terminal("ligne\u{2028}suivante\u{2029}fin"),
            "ligne suivante fin"
        );
        let with_bidi = concat!(
            "safe", "\u{061C}", "\u{200E}", "\u{200F}", "\u{202A}", "\u{202B}", "\u{202C}",
            "\u{202D}", "\u{202E}", "\u{2066}", "\u{2067}", "\u{2068}", "\u{2069}", "text"
        );
        assert_eq!(sanitize_terminal(with_bidi), "safetext");
    }

    #[test]
    fn terminal_columns_parses_valid_env_and_falls_back_to_80() {
        assert_eq!(terminal_columns_from(None), 80);
        assert_eq!(terminal_columns_from(Some("")), 80);
        assert_eq!(terminal_columns_from(Some("0")), 80);
        assert_eq!(terminal_columns_from(Some("-10")), 80);
        assert_eq!(terminal_columns_from(Some("wide")), 80);
        assert_eq!(terminal_columns_from(Some("120")), 120);
        assert_eq!(terminal_columns_from(Some(" 42 ")), 42);
    }

    #[test]
    fn preview_truncation_keeps_single_line_and_respects_utf8_chars() {
        let short = format_preview_line("›", "hello", 10);
        assert_eq!(short, "› hello");
        assert!(short.chars().count() <= 10);

        let truncated = format_preview_line("›", "hello world", 10);
        assert_eq!(truncated, "› hello w…");
        assert_eq!(truncated.chars().count(), 10);

        // Exact char budget does not truncate.
        assert_eq!(format_preview_line("›", "12345678", 10), "› 12345678");

        // French accented text truncates on a UTF-8 character boundary.
        let french = format_preview_line("›", "l'été coûtera naïvement", 12);
        assert_eq!(french, "› l'été coû…");
        assert_eq!(french.chars().count(), 12);

        // Tiny column budgets stay safe without underflow.
        assert_eq!(format_preview_line("›", "hello", 1), "…");
        assert_eq!(format_preview_line("›", "hello", 0), "");

        // Wide CJK characters (width 2) and emoji count by display columns.
        assert_eq!(format_preview_line("›", "你好世界", 10), "› 你好世界");
        assert_eq!(format_preview_line("›", "你好世界", 6), "› 你…");
        assert_eq!(format_preview_line("›", "你好世界", 7), "› 你好…");
        assert_eq!(format_preview_line("›", "🚀ab", 5), "› 🚀…");
        assert_eq!(format_preview_line("›", "🚀ab", 6), "› 🚀ab");

        // Combining marks contribute zero display width and stay attached.
        assert_eq!(format_preview_line("›", "e\u{0301}x", 4), "› e\u{0301}x");
        assert_eq!(format_preview_line("›", "e\u{0301}xy", 4), "› e\u{0301}…");
    }

    #[test]
    fn unsafe_terminal_char_rejects_controls_and_bidi_overrides() {
        assert!(!contains_unsafe_terminal_char("bonjour l'été 🚀"));
        assert!(contains_unsafe_terminal_char("bad\x1btext"));
        assert!(contains_unsafe_terminal_char("bad\ntext"));
        for ch in [
            '\u{061C}', '\u{200E}', '\u{200F}', '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}',
            '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
        ] {
            assert!(contains_unsafe_terminal_char(&format!("a{ch}b")), "{ch:?}");
        }
    }

    #[test]
    fn terminal_writer_clears_open_preview_before_diagnostics_and_on_drop() {
        #[derive(Clone, Default)]
        struct SharedBuf(Arc<Mutex<Vec<u8>>>);

        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let buf = SharedBuf::default();
        {
            let mut term = TerminalWriter::new(buf.clone(), true, 12);
            term.render_partial("preview", "this preview overflows twelve columns");
            term.write_line(format_args!("Recording stopped at the 30-minute limit."));
            // Another preview left open must be cleared automatically on Drop before any error.
            term.render_partial("preview", "live draft");
        }
        let rendered = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert_eq!(
            rendered,
            "\r\x1b[2K› this pre…\r\x1b[2KRecording stopped at the 30-minute limit.\n\r\x1b[2K› live dra…\r\x1b[2K"
        );

        // Commits close the preview line so Drop emits nothing extra.
        let committed = SharedBuf::default();
        {
            let mut term = TerminalWriter::new(committed.clone(), true, 80);
            term.render_partial("preview", "hello");
            term.render_partial("commit", "hello world");
        }
        assert_eq!(
            String::from_utf8(committed.0.lock().unwrap().clone()).unwrap(),
            "\r\x1b[2K› hello\r\x1b[2K› hello world\n"
        );

        // Non-terminal stderr never writes previews or escape sequences.
        let piped = SharedBuf::default();
        {
            let mut term = TerminalWriter::new(piped.clone(), false, 80);
            term.render_partial("preview", "hidden");
            term.write_line(format_args!("status"));
        }
        assert_eq!(
            String::from_utf8(piped.0.lock().unwrap().clone()).unwrap(),
            "status\n"
        );
    }

    #[test]
    fn terminal_writer_never_panics_on_closed_stderr_pipe() {
        struct BrokenPipeWriter;

        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
            }
        }

        let mut term = TerminalWriter::new(BrokenPipeWriter, true, 80);
        term.render_partial("preview", "hello");
        term.write_line(format_args!("diagnostic"));
        term.render_partial("preview", "before drop");
        drop(term);
    }
}
