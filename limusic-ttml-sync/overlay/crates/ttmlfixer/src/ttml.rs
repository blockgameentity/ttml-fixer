//! Deterministic parser for the word-level TTML the backend pipeline renders.
//!
//! The input shape is fixed by `ttml_fixer.services.formatter.render_ttml`:
//!
//! ```text
//!       <p xml:id="L1" style="s1" begin="520ms" end="2410ms"[ data-source-*]>
//!         <span begin="520ms" end="780ms">word</span>
//!         ...
//!       </p>
//! ```
//!
//! Attribute values are XML-escaped by the emitter, so a raw `>` only ever
//! appears as a tag delimiter and hand-rolled scanning is safe. Unknown
//! attributes (including `data-source-line` / `data-source-text`) are ignored.

/// One `<span>`: a word with its aligned time span in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// One `<p>`: a display line with its cue and the words inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub begin_ms: u64,
    pub end_ms: u64,
    pub words: Vec<Word>,
}

impl Line {
    /// The line's display text: its words joined with single spaces.
    pub fn text(&self) -> String {
        self.words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Parse a TTML document into timed lines. Lines without any span are skipped;
/// malformed timing attributes fall back to zero bounds rather than failing the
/// whole document (a bad line must not cost the song its lyrics).
pub fn parse_ttml(input: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut rest = input;
    while let Some(p_start) = rest.find("<p ") {
        rest = &rest[p_start..];
        let Some(tag_end) = rest.find('>') else { break };
        let tag = &rest[..tag_end];
        let body_start = tag_end + 1;
        let Some(body_end) = rest[body_start..].find("</p>") else {
            break;
        };
        let body = &rest[body_start..body_start + body_end];

        let words = parse_spans(body);
        if !words.is_empty() {
            let begin_ms = attr_ms(tag, "begin").unwrap_or_else(|| words[0].start_ms);
            let end_ms = attr_ms(tag, "end")
                .unwrap_or_else(|| words.iter().map(|w| w.end_ms).max().unwrap_or(0));
            lines.push(Line {
                begin_ms,
                end_ms,
                words,
            });
        }
        rest = &rest[body_start + body_end + 4..];
    }
    lines
}

/// Parse every `<span begin="…ms" end="…ms">text</span>` in a line body.
fn parse_spans(body: &str) -> Vec<Word> {
    let mut words = Vec::new();
    let mut rest = body;
    while let Some(span_start) = rest.find("<span ") {
        rest = &rest[span_start..];
        let Some(tag_end) = rest.find('>') else { break };
        let tag = &rest[..tag_end];
        let text_start = tag_end + 1;
        let Some(text_end) = rest[text_start..].find("</span>") else {
            break;
        };
        words.push(Word {
            text: unescape(&rest[text_start..text_start + text_end]),
            start_ms: attr_ms(tag, "begin").unwrap_or(0),
            end_ms: attr_ms(tag, "end").unwrap_or(0),
        });
        rest = &rest[text_start + text_end + 7..];
    }
    words
}

/// Read `name="123ms"` as milliseconds. Anything else yields `None`.
fn attr_ms(tag: &str, name: &str) -> Option<u64> {
    let pat = format!("{name}=\"");
    let at = tag.find(&pat)? + pat.len();
    let value = &tag[at..];
    let end = value.find('"')?;
    let digits = value[..end].strip_suffix("ms")?;
    digits.parse().ok()
}

/// Unescape the XML entities the emitter produces (`xml.sax.saxutils.escape`
/// plus `&quot;` in attributes) and the numeric references.
fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let Some(semi) = rest.find(';') else {
            out.push_str(rest);
            return out;
        };
        let entity = &rest[1..semi];
        let replacement = match entity {
            "amp" => Some("&"),
            "lt" => Some("<"),
            "gt" => Some(">"),
            "quot" => Some("\""),
            "apos" => Some("'"),
            _ => None,
        };
        if let Some(r) = replacement {
            out.push_str(r);
        } else if let Some(code) = entity
            .strip_prefix("#x")
            .or_else(|| entity.strip_prefix("#X"))
        {
            match u32::from_str_radix(code, 16).ok().and_then(char::from_u32) {
                Some(c) => out.push(c),
                None => {
                    out.push_str(&rest[..=semi]);
                }
            }
        } else if let Some(code) = entity.strip_prefix('#') {
            match code.parse::<u32>().ok().and_then(char::from_u32) {
                Some(c) => out.push(c),
                None => {
                    out.push_str(&rest[..=semi]);
                }
            }
        } else {
            // Not an entity we know: keep the text verbatim.
            out.push_str(&rest[..=semi]);
        }
        rest = &rest[semi + 1..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A document in the exact shape `formatter.render_ttml` produces.
    const FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml"
    xmlns:tts="http://www.w3.org/ns/ttml#styling"
    xmlns:ttp="http://www.w3.org/ns/ttml#parameter"
    ttp:timeBase="media"
    xml:lang="en">
  <head>
    <styling>
      <style xml:id="s1" tts:textAlign="center" tts:fontFamily="sans-serif"
             tts:fontSize="24px" tts:color="white"/>
    </styling>
  </head>
  <body>
    <div>
      <p xml:id="L1" style="s1" begin="520ms" end="2410ms">
        <span begin="520ms" end="780ms">Hello</span>
        <span begin="800ms" end="1200ms">&amp;</span>
        <span begin="1300ms" end="2410ms">goodbye&#8230;</span>
      </p>
      <p xml:id="L2" style="s1" begin="2500ms" end="3000ms" data-source-line="1" data-source-text="next &quot;line&quot;">
        <span begin="2500ms" end="3000ms">next</span>
      </p>
    </div>
  </body>
</tt>"#;

    #[test]
    fn parses_lines_words_and_times() {
        let lines = parse_ttml(FIXTURE);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].begin_ms, 520);
        assert_eq!(lines[0].end_ms, 2410);
        assert_eq!(lines[0].words.len(), 3);
        assert_eq!(lines[0].words[0].text, "Hello");
        assert_eq!(lines[0].words[1].start_ms, 800);
        assert_eq!(lines[0].text(), "Hello & goodbye…");
        assert_eq!(lines[1].begin_ms, 2500);
        assert_eq!(lines[1].words[0].text, "next");
    }

    #[test]
    fn line_bounds_fall_back_to_word_times() {
        let lines =
            parse_ttml(r#"<p xml:id="L1" style="s1"><span begin="10ms" end="20ms">a</span></p>"#);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].begin_ms, 10);
        assert_eq!(lines[0].end_ms, 20);
    }

    #[test]
    fn empty_and_lineless_documents_yield_nothing() {
        assert!(parse_ttml("").is_empty());
        assert!(parse_ttml("<tt></tt>").is_empty());
        assert!(
            parse_ttml("<p xml:id=\"L1\" style=\"s1\" begin=\"0ms\" end=\"1ms\"></p>").is_empty()
        );
    }

    #[test]
    fn unescapes_entities_and_numeric_references() {
        assert_eq!(
            unescape("a &amp; b &lt;c&gt; &quot;d&quot; &apos;e&apos;"),
            "a & b <c> \"d\" 'e'"
        );
        assert_eq!(unescape("&#8230;&#x2026;"), "……");
        assert_eq!(unescape("50% &unknown; &#zz;"), "50% &unknown; &#zz;");
    }
}
