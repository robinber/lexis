//! Terminal preview display policies for `lexis-cli`.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum PreviewDisplay {
    /// Display each preview draft immediately as received.
    #[default]
    Replace,
    /// Hide an unconfirmed trailing word until the next preview agrees or the segment commits.
    DeferOne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TokenSpan {
    start: usize,
    end: usize,
}

/// Stateful per-segment terminal preview renderer.
#[derive(Debug)]
pub(crate) struct PreviewRenderer {
    policy: PreviewDisplay,
    previous: Vec<String>,
}

impl PreviewRenderer {
    /// Create a preview renderer using the given terminal display policy.
    #[must_use]
    pub(crate) fn new(policy: PreviewDisplay) -> Self {
        Self {
            policy,
            previous: Vec::new(),
        }
    }

    /// Update renderer state for an incoming segment event and return the slice to display.
    ///
    /// Non-preview events (`commit`, `review`, `raw`, `final`, etc.) clear confirmation history
    /// and return `text` unchanged.
    pub(crate) fn update<'a>(&mut self, kind: &str, text: &'a str) -> &'a str {
        if kind != "preview" {
            self.previous.clear();
            return text;
        }
        match self.policy {
            PreviewDisplay::Replace => text,
            PreviewDisplay::DeferOne => {
                let tokens = tokenize(text);
                let confirmed = self
                    .previous
                    .iter()
                    .zip(&tokens)
                    .take_while(|(prev, span)| {
                        text.get(span.start..span.end)
                            .is_some_and(|token| prev.as_str() == token)
                    })
                    .count();
                // Replace prior tokens before deferring so a hidden word never confirms itself.
                self.previous.clear();
                self.previous.extend(
                    tokens
                        .iter()
                        .filter_map(|span| text.get(span.start..span.end).map(str::to_owned)),
                );
                if tokens.len() > 1 && tokens.len() > confirmed {
                    let show = tokens.len() - 1;
                    tokens
                        .get(show - 1)
                        .and_then(|span| text.get(..span.end))
                        .unwrap_or(text)
                } else {
                    text
                }
            }
        }
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn next_is_word(rest: &str) -> bool {
    rest.chars().next().is_some_and(is_word_char)
}

fn take_ascii_digits(input: &str) -> &str {
    input.trim_start_matches(|ch: char| ch.is_ascii_digit())
}

fn strip_sep_and_digits(input: &str) -> Option<&str> {
    let after_sep = input.strip_prefix(['.', ','])?;
    let tail = take_ascii_digits(after_sep);
    (tail.len() < after_sep.len()).then_some(tail)
}

fn strip_exponent(input: &str) -> Option<&str> {
    let after_exp = input.strip_prefix(['e', 'E'])?;
    let after_sign = after_exp
        .strip_prefix(['+', '-', '\u{2212}'])
        .unwrap_or(after_exp);
    let tail = take_ascii_digits(after_sign);
    (tail.len() < after_sign.len()).then_some(tail)
}

fn is_command_char(ch: char) -> bool {
    is_word_char(ch) || ch == '-'
}

fn match_slash_command(rest: &str, prev_is_word: bool) -> Option<&str> {
    if prev_is_word {
        return None;
    }
    let mut cur = rest.strip_prefix('/')?;
    loop {
        let tail = cur.trim_start_matches(is_command_char);
        if tail.len() == cur.len() {
            return None;
        }
        cur = tail;
        let mut sep_chars = cur.chars();
        if let Some(':' | '.') = sep_chars.next()
            && sep_chars.clone().next().is_some_and(is_command_char)
        {
            cur = sep_chars.as_str();
            continue;
        }
        return (!next_is_word(cur)).then_some(cur);
    }
}

fn match_number_literal(rest: &str, prev_is_word: bool) -> Option<&str> {
    let (after_sign, before_dot_is_word) = match rest.strip_prefix(['+', '-', '\u{2212}']) {
        Some(_) if prev_is_word => return None,
        Some(after) => (after, false),
        None => (rest, prev_is_word),
    };

    let mut cur = take_ascii_digits(after_sign);
    if cur.len() < after_sign.len() {
        let mut prev_group_end = None;
        while let Some(next) = strip_sep_and_digits(cur) {
            prev_group_end = Some(cur);
            cur = next;
        }
        if let Some(exp_tail) = strip_exponent(cur)
            && !next_is_word(exp_tail)
        {
            return Some(exp_tail);
        }
        if !next_is_word(cur) {
            return Some(cur);
        }
        return prev_group_end;
    }

    if !before_dot_is_word && let Some(cur) = strip_sep_and_digits(after_sign) {
        if let Some(exp_tail) = strip_exponent(cur)
            && !next_is_word(exp_tail)
        {
            return Some(exp_tail);
        }
        if !next_is_word(cur) {
            return Some(cur);
        }
    }

    None
}

fn match_word(rest: &str) -> Option<&str> {
    let mut cur = rest.trim_start_matches(is_word_char);
    if cur.len() == rest.len() {
        return None;
    }
    while let Some(next) = strip_sep_and_digits(cur) {
        cur = next;
    }
    Some(cur)
}

/// Split text into the byte spans that count as one word when deferring a preview.
fn tokenize(text: &str) -> Vec<TokenSpan> {
    let mut tokens = Vec::new();
    let mut rest = text;
    let mut prev_is_word = false;

    while !rest.is_empty() {
        let start = text.len() - rest.len();
        let matched = match_slash_command(rest, prev_is_word)
            .or_else(|| match_number_literal(rest, prev_is_word))
            .or_else(|| match_word(rest));
        if let Some(tail) = matched {
            let end = text.len() - tail.len();
            tokens.push(TokenSpan { start, end });
            prev_is_word = text
                .get(start..end)
                .and_then(|token| token.chars().next_back())
                .is_some_and(is_word_char);
            rest = tail;
        } else {
            let mut chars = rest.chars();
            let Some(ch) = chars.next() else {
                break;
            };
            prev_is_word = is_word_char(ch);
            rest = chars.as_str();
        }
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_strings(text: &str) -> Vec<&str> {
        tokenize(text)
            .into_iter()
            .map(|span| &text[span.start..span.end])
            .collect()
    }

    #[test]
    fn defer_one_shows_single_word_and_empty_immediately() {
        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", ""), "");
        assert_eq!(renderer.update("preview", "..."), "...");
        assert_eq!(renderer.update("preview", "bonjour"), "bonjour");

        let mut punctuated = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(punctuated.update("preview", "bonjour !"), "bonjour !");

        let mut command = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(command.update("preview", "/check-cpu"), "/check-cpu");

        let mut number = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(number.update("preview", "−12,5"), "−12,5");
    }

    #[test]
    fn defer_one_defers_unconfirmed_tail_and_confirms_next() {
        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        let drafts = [
            "very",
            "very very",
            "very very",
            "very very late",
            "very very late",
        ];
        let displayed: Vec<_> = drafts
            .into_iter()
            .map(|text| renderer.update("preview", text))
            .collect();
        assert_eq!(
            displayed,
            ["very", "very", "very very", "very very", "very very late",]
        );
    }

    #[test]
    fn defer_one_extends_shrinks_and_revises_earlier_words() {
        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", "old old word"), "old old");
        assert_eq!(renderer.update("preview", "old old word"), "old old word");
        // Revising earlier words drops confirmation to 0, so the trailing word hides again.
        assert_eq!(renderer.update("preview", "new new word"), "new new");
        assert_eq!(renderer.update("preview", "new new word"), "new new word");
        // Shrinking to an already confirmed prefix displays the full prefix immediately.
        assert_eq!(renderer.update("preview", "new new"), "new new");
        // Revising the trailing word after shrinking hides the unconfirmed replacement.
        assert_eq!(renderer.update("preview", "new other"), "new");
        assert_eq!(renderer.update("preview", "new other"), "new other");
    }

    #[test]
    fn empty_and_punctuation_previews_reset_confirmation_state() {
        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", "one two"), "one");
        assert_eq!(renderer.update("preview", "one two"), "one two");
        assert_eq!(renderer.update("preview", ""), "");
        assert_eq!(renderer.update("preview", "one two"), "one");
        assert_eq!(renderer.update("preview", "..."), "...");
        assert_eq!(renderer.update("preview", "one two"), "one");
    }

    #[test]
    fn tokenizer_keeps_slash_commands_intact() {
        assert_eq!(token_strings("/doc"), ["/doc"]);
        assert_eq!(token_strings("/check-cpu"), ["/check-cpu"]);
        assert_eq!(token_strings("/agent:explain"), ["/agent:explain"]);
        assert_eq!(token_strings("/team.service:sync"), ["/team.service:sync"]);
        assert_eq!(token_strings("/a:b."), ["/a:b"]);
        assert_eq!(token_strings("/agent:"), ["/agent"]);
        assert_eq!(token_strings("/foo..bar"), ["/foo", "bar"]);
        assert_eq!(token_strings("/foo_bar"), ["/foo_bar"]);
        assert_eq!(token_strings("/Δelta-2"), ["/Δelta-2"]);
        assert_eq!(token_strings("/-"), ["/-"]);
        assert_eq!(token_strings("(/doc)"), ["/doc"]);
        assert_eq!(token_strings("foo/bar"), ["foo", "bar"]);
        assert_eq!(token_strings("//doc"), ["/doc"]);
        assert_eq!(token_strings("/a/b"), ["/a", "b"]);
        assert_eq!(token_strings("/a-/b"), ["/a-", "/b"]);
        assert_eq!(token_strings("/"), Vec::<&str>::new());
        assert_eq!(token_strings("run /check-cpu"), ["run", "/check-cpu"]);
        assert_eq!(
            token_strings("run /agent:explain"),
            ["run", "/agent:explain"]
        );

        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", "run /check-cpu"), "run");
        assert_eq!(
            renderer.update("preview", "run /check-cpu"),
            "run /check-cpu"
        );
        // Case change in a slash command resets agreement on that token.
        assert_eq!(renderer.update("preview", "run /Check-cpu"), "run");

        let mut compound = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(compound.update("preview", "run /agent:explain"), "run");
        assert_eq!(
            compound.update("preview", "run /agent:explain"),
            "run /agent:explain"
        );
        assert_eq!(compound.update("preview", "run /team.service:sync"), "run");
        assert_eq!(
            compound.update("preview", "run /team.service:sync"),
            "run /team.service:sync"
        );
    }

    #[test]
    fn tokenizer_handles_numbers_exponents_and_word_hyphens() {
        assert_eq!(token_strings("-12,5"), ["-12,5"]);
        assert_eq!(token_strings("−12,5"), ["−12,5"]);
        assert_eq!(token_strings("+3.14"), ["+3.14"]);
        assert_eq!(token_strings(".5"), [".5"]);
        assert_eq!(token_strings(",5"), [",5"]);
        assert_eq!(token_strings("-.5"), ["-.5"]);
        assert_eq!(token_strings("x=-.5"), ["x", "-.5"]);
        assert_eq!(token_strings("1e-3"), ["1e-3"]);
        assert_eq!(token_strings("1E−4"), ["1E−4"]);
        assert_eq!(token_strings("1.2.3"), ["1.2.3"]);
        assert_eq!(token_strings("1,000,000"), ["1,000,000"]);
        assert_eq!(token_strings("v1.2.3"), ["v1.2.3"]);
        assert_eq!(token_strings("1..2"), ["1", ".2"]);

        // Hyphens inside words and ranges remain separators.
        assert_eq!(token_strings("foo-bar"), ["foo", "bar"]);
        assert_eq!(token_strings("tool-2"), ["tool", "2"]);
        assert_eq!(token_strings("1-3"), ["1", "3"]);
        assert_eq!(token_strings("1--3"), ["1", "-3"]);

        // A number directly followed by a word character ends at its last separator.
        assert_eq!(token_strings("-12px"), ["12px"]);
        assert_eq!(token_strings("-12.5px"), ["-12", "5px"]);
        assert_eq!(token_strings("1e-3px"), ["1e", "3px"]);
        assert_eq!(token_strings("1.2e3.4"), ["1.2e3", "4"]);
        assert_eq!(token_strings("1.2e-3a"), ["1", "2e", "3a"]);
        assert_eq!(token_strings("3.14_15"), ["3", "14_15"]);
        assert_eq!(token_strings("m²"), ["m²"]);
        assert_eq!(token_strings("3.5²"), ["3", "5²"]);

        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", "temp −12,5"), "temp");
        assert_eq!(renderer.update("preview", "temp −12,5"), "temp −12,5");
        assert_eq!(renderer.update("preview", "temp +12,5"), "temp");
        assert_eq!(renderer.update("preview", "val 1e-3"), "val");
        assert_eq!(renderer.update("preview", "val 1e-3"), "val 1e-3");
    }

    #[test]
    fn tokenizer_and_renderer_handle_french_accents_and_apostrophes() {
        assert_eq!(token_strings("l'eau"), ["l", "eau"]);
        assert_eq!(token_strings("l’eau"), ["l", "eau"]);
        assert_eq!(token_strings("aujourd'hui"), ["aujourd", "hui"]);
        assert_eq!(
            token_strings("été coûtera naïvement œuvre"),
            ["été", "coûtera", "naïvement", "œuvre"]
        );
        assert_eq!(token_strings("café_2.0"), ["café_2.0"]);

        let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(renderer.update("preview", "été chaud"), "été");
        assert_eq!(renderer.update("preview", "été chaud"), "été chaud");

        let mut apostrophe = PreviewRenderer::new(PreviewDisplay::DeferOne);
        assert_eq!(apostrophe.update("preview", "l'eau"), "l");
        assert_eq!(apostrophe.update("preview", "l'eau"), "l'eau");
        assert_eq!(apostrophe.update("preview", "coût −12,5"), "coût");
        assert_eq!(apostrophe.update("preview", "coût −12,5"), "coût −12,5");
    }

    #[test]
    fn commit_and_review_reset_state_and_return_full_text() {
        for kind in ["commit", "review"] {
            let mut renderer = PreviewRenderer::new(PreviewDisplay::DeferOne);
            assert_eq!(renderer.update("preview", "one two"), "one");
            assert_eq!(renderer.update("preview", "one two"), "one two");
            assert_eq!(renderer.update(kind, "one two three"), "one two three");
            // Next preview must start fresh with 0 confirmed tokens.
            assert_eq!(renderer.update("preview", "one two"), "one");
            assert_eq!(renderer.update(kind, ""), "");
            assert_eq!(renderer.update("preview", "one two"), "one");
        }
    }

    #[test]
    fn replace_policy_returns_input_unchanged() {
        let mut renderer = PreviewRenderer::new(PreviewDisplay::Replace);
        for (kind, text) in [
            ("preview", ""),
            ("preview", "one"),
            ("preview", "one two"),
            ("preview", "été /doc −12,5"),
            ("commit", "one two"),
            ("review", "bad"),
        ] {
            assert_eq!(renderer.update(kind, text), text);
        }
    }
}
