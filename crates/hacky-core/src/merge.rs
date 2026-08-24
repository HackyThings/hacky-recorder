//! Interleaving per-track transcripts into one ordered, track-labeled transcript.
//!
//! Because each track was captured from its own endpoint, the label for every segment is
//! fixed by its source track. There is no clustering step and no chance of two
//! acoustically similar sources collapsing into one label. All that remains is ordering,
//! which is exact: every track was placed on the same session clock by
//! [`crate::timeline`], so sorting by start time reproduces the original ordering.
//!
//! The one case this cannot resolve is several sources already mixed into a single
//! endpoint, since an application may combine them into one output stream before the
//! operating system ever sees it. Splitting those apart needs diarization, which is
//! out of scope here.

use serde::Serialize;

/// A span of transcribed speech, relative to the start of the session.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Segment {
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

/// Everything one endpoint produced.
#[derive(Debug, Clone, Serialize)]
pub struct TrackTranscript {
    /// The name the user gave this track, used verbatim as the speaker label.
    pub speaker: String,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LabeledSegment {
    pub speaker: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

/// Whether a segment is speech rather than an artefact of near-silence.
///
/// Whisper does not return nothing when it hears nothing. It returns a full stop, or a
/// bracketed marker, or an entire plausible sentence it invented. Anything without a
/// letter or a digit in it does not belong in a transcript, and the explicit markers
/// below turn up often enough on tracks with no speech to be worth naming.
pub fn is_real_speech(text: &str) -> bool {
    let trimmed = text.trim();

    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }

    // Whisper writes non-speech as an annotation in brackets: (Music), [BLANK_AUDIO],
    // (wind blowing), (speaking in foreign language). Matching the shape rather than a
    // list of known phrases catches the ones nobody thought to enumerate. A line that is
    // merely parenthesised in passing still contains text outside the brackets, so this
    // only fires when the entire line is one annotation.
    let bracketed = (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'));
    if bracketed && !trimmed[1..trimmed.len() - 1].contains(['(', '[']) {
        return false;
    }

    true
}

/// Remove any leading words of `current` that simply repeat the end of `previous`.
///
/// Short windows make the model re-emit the phrase it just produced, so two consecutive
/// windows read as "consecutive windows" then "consecutive windows from the same speaker".
/// Comparing whole words rather than raw strings means punctuation and casing differences
/// between the two renderings do not hide the overlap.
///
/// Returns an empty string when `current` was entirely a repeat.
pub fn strip_repeated_prefix(previous: &str, current: &str) -> String {
    /// Longest overlap worth looking for. Beyond this it is more likely that the audio
    /// genuinely contained a repeat.
    const MAX_OVERLAP_WORDS: usize = 20;
    /// Shortest overlap worth removing, for the same reason `collapse_repeated_phrases`
    /// has a floor: one word matching across a window boundary is usually genuine
    /// speech, not a re-emitted phrase. Stripping it turns "...that's fine, yeah." then
    /// "Yeah, so let's start" into "so let's start" and loses a real word.
    const MIN_OVERLAP_WORDS: usize = 2;

    let previous_words: Vec<String> = previous
        .split_whitespace()
        .map(normalize_for_repeat)
        .filter(|w| !w.is_empty())
        .collect();
    let current_raw: Vec<&str> = current.split_whitespace().collect();
    let current_words: Vec<String> = current_raw
        .iter()
        .copied()
        .map(normalize_for_repeat)
        .collect();

    if previous_words.is_empty() || current_words.is_empty() {
        return current.trim().to_string();
    }

    let limit = MAX_OVERLAP_WORDS
        .min(previous_words.len())
        .min(current_words.len());

    // Prefer the longest overlap, so a repeated phrase is removed whole.
    for length in (MIN_OVERLAP_WORDS..=limit).rev() {
        let previous_tail = &previous_words[previous_words.len() - length..];
        let current_head = &current_words[..length];
        if previous_tail == current_head {
            return current_raw[length..].join(" ");
        }
    }

    current.trim().to_string()
}

/// Collapse a phrase that the model emitted twice in a row inside one line.
///
/// Short windows make Whisper loop, producing "consecutive windows consecutive windows"
/// as a single segment. Only immediately adjacent repeats are collapsed, and only of two
/// words or more: a single repeated word often occurs in genuine speech ("that that was
/// the problem"), while a repeated phrase almost never is.
///
/// This is applied to the live preview only. The batch pass has full context, rarely
/// loops, and is the transcript that is kept, so it is left exactly as the model wrote it.
pub fn collapse_repeated_phrases(text: &str) -> String {
    /// Below this, a repeat is more likely to be real speech than a decoder loop.
    const MIN_REPEAT_WORDS: usize = 2;
    /// Above this, treat it as genuine repetition rather than a loop.
    const MAX_REPEAT_WORDS: usize = 12;

    let words: Vec<&str> = text.split_whitespace().collect();
    let normalized: Vec<String> = words.iter().copied().map(normalize_for_repeat).collect();

    let mut kept: Vec<&str> = Vec::with_capacity(words.len());
    let mut index = 0;

    while index < words.len() {
        let longest = MAX_REPEAT_WORDS.min(index).min(words.len() - index);
        let mut collapsed = false;

        // Longest first, so "a b a b" collapses as one phrase rather than two words.
        for length in (MIN_REPEAT_WORDS..=longest).rev() {
            if normalized[index - length..index] == normalized[index..index + length] {
                index += length;
                collapsed = true;
                break;
            }
        }

        if !collapsed {
            kept.push(words[index]);
            index += 1;
        }
    }

    kept.join(" ")
}

/// Reduce a line to a form that ignores casing and punctuation, for comparing two lines
/// that are the same words.
pub fn normalize_for_repeat(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Interleave tracks into a single ordered transcript.
///
/// Ties are broken by the order the tracks were passed in, which keeps output stable
/// across runs.
pub fn merge(tracks: &[TrackTranscript]) -> Vec<LabeledSegment> {
    let mut out: Vec<(usize, LabeledSegment)> = tracks
        .iter()
        .enumerate()
        .flat_map(|(track_index, track)| {
            track.segments.iter().map(move |segment| {
                (
                    track_index,
                    LabeledSegment {
                        speaker: track.speaker.clone(),
                        start_secs: segment.start_secs,
                        end_secs: segment.end_secs,
                        text: segment.text.trim().to_string(),
                    },
                )
            })
        })
        .filter(|(_, segment)| is_real_speech(&segment.text))
        .collect();

    out.sort_by(|(a_track, a), (b_track, b)| {
        a.start_secs
            .partial_cmp(&b.start_secs)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a_track.cmp(b_track))
    });

    out.into_iter().map(|(_, segment)| segment).collect()
}

/// Join runs of consecutive segments from the same speaker into single blocks.
///
/// Whisper emits a segment every few seconds, which reads as stutter over a long run
/// of continuous speech on one track. `max_gap_secs` guards against gluing together two runs that
/// merely happen to be uninterrupted.
/// How long a pause has to run before the same speaker starts a new line.
///
/// One track running without a real break should read as one paragraph, not as a column
/// of fragments cut wherever a transcription window happened to end. But a genuine pause
/// is a new thought, and it deserves its own line and its own timestamp so the transcript
/// can be scanned by time rather than read start to finish.
///
/// Lives here because the live preview and the batch transcript have to agree on it.
/// They did not: the batch pass broke at 1.5 s while the preview never broke at all, so a
/// single speaker accumulated into one unbounded paragraph on screen and then re-flowed
/// completely the moment the batch result replaced it.
pub const PAUSE_BREAK_SECS: f64 = 5.0;

/// The gap to actually compare timestamps against.
///
/// Segments are anchored by [`crate::live::speech_regions`], which pads every region by
/// [`crate::live::VAD_PADDING_SECS`] on both sides so a quiet first consonant is not
/// clipped off the audio handed to the model. That padding eats into the silence between
/// two adjacent segments, so the gap they appear to leave is shorter than the pause that
/// actually separated them, by twice the padding. Comparing [`PAUSE_BREAK_SECS`] directly
/// against those timestamps would quietly demand a 5.4 s pause to register as a 5 s one,
/// which is exactly the failure this is here to prevent.
///
/// Erring slightly toward breaking is the right way to be wrong: an extra line break is a
/// cosmetic annoyance, while a pause that never breaks makes the whole session read as one
/// unbroken paragraph.
pub fn pause_break_gap() -> f64 {
    PAUSE_BREAK_SECS - 2.0 * crate::live::VAD_PADDING_SECS
}

pub fn coalesce(segments: &[LabeledSegment], max_gap_secs: f64) -> Vec<LabeledSegment> {
    let mut out: Vec<LabeledSegment> = Vec::new();

    for segment in segments {
        match out.last_mut() {
            Some(previous)
                if previous.speaker == segment.speaker
                    && segment.start_secs - previous.end_secs <= max_gap_secs =>
            {
                previous.text.push(' ');
                previous.text.push_str(&segment.text);
                previous.end_secs = segment.end_secs;
            }
            _ => out.push(segment.clone()),
        }
    }

    out
}

pub fn to_markdown(segments: &[LabeledSegment], title: &str) -> String {
    let mut out = format!("# {title}\n\n");
    for segment in segments {
        out.push_str(&format!(
            "**{}** [{}]\n\n{}\n\n",
            segment.speaker,
            timestamp(segment.start_secs),
            segment.text
        ));
    }
    out
}

pub fn to_srt(segments: &[LabeledSegment]) -> String {
    let mut out = String::new();
    for (index, segment) in segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}: {}\n\n",
            index + 1,
            srt_timestamp(segment.start_secs),
            srt_timestamp(segment.end_secs),
            segment.speaker,
            segment.text
        ));
    }
    out
}

pub fn to_json(segments: &[LabeledSegment]) -> serde_json::Result<String> {
    serde_json::to_string_pretty(segments)
}

/// Appends transcript lines to a file as they are produced.
///
/// The live pass writes through this so a crash keeps whatever was transcribed before it,
/// on the same reasoning that keeps audio streaming to disk rather than waiting in memory.
/// Every line is flushed, since a buffered transcript is exactly as lost as no transcript.
pub struct TranscriptLog {
    file: std::fs::File,
    path: std::path::PathBuf,
    /// Which track the last line came from, so an unbroken run keeps reading as one
    /// paragraph.
    last_speaker: Option<String>,
}

impl TranscriptLog {
    pub fn create(path: &std::path::Path, title: &str) -> std::io::Result<Self> {
        use std::io::Write;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(path)?;
        writeln!(file, "# {title}\n")?;
        writeln!(
            file,
            "_Live transcript. Replaced by the full-track pass when recording stops._\n"
        )?;
        file.flush()?;

        Ok(Self {
            file,
            path: path.to_path_buf(),
            last_speaker: None,
        })
    }

    /// Append a line, continuing the current paragraph when the speaker has not changed.
    ///
    /// The live pass emits a window every few seconds, and a window boundary rarely lands
    /// on a sentence boundary, so writing a fresh heading each time turns one continuous
    /// run into a column of fragments. Continuations are appended instead, which is still
    /// strictly append-only and so still survives a crash.
    pub fn append(&mut self, speaker: &str, start_secs: f64, text: &str) -> std::io::Result<()> {
        use std::io::Write;

        let text = text.trim();
        let same_speaker = self.last_speaker.as_deref() == Some(speaker);

        if same_speaker {
            write!(self.file, " {text}")?;
        } else {
            if self.last_speaker.is_some() {
                writeln!(self.file, "\n")?;
            }
            write!(
                self.file,
                "**{}** [{}]\n\n{}",
                speaker,
                timestamp(start_secs),
                text
            )?;
            self.last_speaker = Some(speaker.to_string());
        }

        self.file.flush()
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

fn timestamp(secs: f64) -> String {
    let total = secs.max(0.0) as u64;
    format!(
        "{:02}:{:02}:{:02}",
        total / 3600,
        (total % 3600) / 60,
        total % 60
    )
}

fn srt_timestamp(secs: f64) -> String {
    let clamped = secs.max(0.0);
    let total = clamped as u64;
    let millis = ((clamped - total as f64) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        total / 3600,
        (total % 3600) / 60,
        total % 60,
        millis
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(start: f64, end: f64, text: &str) -> Segment {
        Segment {
            start_secs: start,
            end_secs: end,
            text: text.to_string(),
        }
    }

    fn tracks() -> Vec<TrackTranscript> {
        vec![
            TrackTranscript {
                speaker: "Track A".into(),
                segments: vec![segment(1.0, 2.0, "alpha"), segment(5.0, 6.0, "charlie")],
            },
            TrackTranscript {
                speaker: "Track B".into(),
                segments: vec![segment(2.5, 4.0, "bravo"), segment(6.5, 7.0, "delta")],
            },
        ]
    }

    #[test]
    fn merges_into_start_time_order() {
        let merged = merge(&tracks());
        let order: Vec<_> = merged
            .iter()
            .map(|s| (s.speaker.as_str(), s.text.as_str()))
            .collect();

        assert_eq!(
            order,
            vec![
                ("Track A", "alpha"),
                ("Track B", "bravo"),
                ("Track A", "charlie"),
                ("Track B", "delta"),
            ]
        );
    }

    #[test]
    fn empty_and_whitespace_segments_are_dropped() {
        let tracks = vec![TrackTranscript {
            speaker: "Track A".into(),
            segments: vec![segment(0.0, 1.0, "   "), segment(1.0, 2.0, " kept ")],
        }];
        let merged = merge(&tracks);

        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "kept");
    }

    #[test]
    fn simultaneous_segments_keep_a_stable_order() {
        let tracks = vec![
            TrackTranscript {
                speaker: "Track A".into(),
                segments: vec![segment(0.0, 1.0, "alpha")],
            },
            TrackTranscript {
                speaker: "Track B".into(),
                segments: vec![segment(0.0, 1.0, "bravo")],
            },
        ];
        let merged = merge(&tracks);

        // Both speakers started at exactly 0.0; neither is lost and the input order
        // decides. Overlapping tracks both survive, which a single mixed track cannot do.
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].speaker, "Track A");
        assert_eq!(merged[1].speaker, "Track B");
    }

    /// The whole point of capturing each source on its own endpoint: when two tracks
    /// talk over each other, neither side is lost, truncated, or attributed to the other.
    /// A single mixed track cannot do this, because there is only one signal to decode.
    #[test]
    fn speech_that_overlaps_keeps_both_tracks_intact() {
        let tracks = vec![
            TrackTranscript {
                speaker: "Track A".into(),
                segments: vec![
                    segment(0.0, 4.0, "alpha bravo charlie delta echo"),
                    segment(6.0, 8.0, "foxtrot golf"),
                ],
            },
            TrackTranscript {
                speaker: "Track B".into(),
                // Starts before track A has finished, and ends after. Genuine overlap.
                segments: vec![segment(3.0, 5.5, "hotel india juliett")],
            },
        ];

        let merged = merge(&tracks);
        assert_eq!(
            merged.len(),
            3,
            "no segment may be dropped when speech overlaps"
        );

        // Ordered by when each track's speech started.
        assert_eq!(merged[0].speaker, "Track A");
        assert_eq!(merged[1].speaker, "Track B");
        assert_eq!(merged[2].speaker, "Track A");

        // Both sides survive word for word. Neither was cut short by the other.
        assert_eq!(merged[0].text, "alpha bravo charlie delta echo");
        assert_eq!(merged[1].text, "hotel india juliett");

        // The overlap is still visible in the timings: track B starts before track A ends.
        assert!(merged[1].start_secs < merged[0].end_secs);
    }

    #[test]
    fn coalesce_does_not_merge_across_an_intervening_segment() {
        // Track A stops and then resumes. Those are two runs, not one, and gluing them
        // together would put track B's segment in the wrong place.
        let merged = vec![
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 0.0,
                end_secs: 4.0,
                text: "alpha bravo".into(),
            },
            LabeledSegment {
                speaker: "Track B".into(),
                start_secs: 3.0,
                end_secs: 5.5,
                text: "charlie delta".into(),
            },
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 6.0,
                end_secs: 8.0,
                text: "echo foxtrot".into(),
            },
        ];

        let joined = coalesce(&merged, 1.5);
        assert_eq!(joined.len(), 3);
        assert_eq!(joined[1].speaker, "Track B");
    }

    #[test]
    fn coalesce_joins_the_same_track_across_small_gaps() {
        let merged = vec![
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 0.0,
                end_secs: 2.0,
                text: "first part".into(),
            },
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 2.2,
                end_secs: 4.0,
                text: "second part".into(),
            },
            LabeledSegment {
                speaker: "Track B".into(),
                start_secs: 4.5,
                end_secs: 5.0,
                text: "charlie".into(),
            },
        ];
        let joined = coalesce(&merged, 1.0);

        assert_eq!(joined.len(), 2);
        assert_eq!(joined[0].text, "first part second part");
        assert_eq!(joined[0].end_secs, 4.0);
        assert_eq!(joined[1].speaker, "Track B");
    }

    #[test]
    fn coalesce_respects_the_gap_limit() {
        let merged = vec![
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 0.0,
                end_secs: 2.0,
                text: "a".into(),
            },
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 30.0,
                end_secs: 31.0,
                text: "b".into(),
            },
        ];

        assert_eq!(coalesce(&merged, 1.0).len(), 2);
    }

    /// The policy the window and the batch transcript both apply: one speaker talking
    /// through short gaps is one paragraph, and a real pause starts a new line with its
    /// own timestamp. Pinned here because the UI hard-codes the same number, and the two
    /// drifting apart would make the transcript re-flow when the batch pass lands.
    #[test]
    fn a_long_pause_breaks_a_line_even_within_one_track() {
        let merged = vec![
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 0.0,
                end_secs: 4.0,
                text: "alpha".into(),
            },
            // Two seconds later: still the same thought, so still one paragraph.
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 6.0,
                end_secs: 8.0,
                text: "carrying on".into(),
            },
            // Six seconds after that: a real pause, so a new line and a new timestamp.
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 14.0,
                end_secs: 16.0,
                text: "something else".into(),
            },
        ];

        let joined = coalesce(&merged, pause_break_gap());

        assert_eq!(joined.len(), 2, "the pause should have started a new line");
        assert_eq!(joined[0].text, "alpha carrying on");
        assert_eq!(joined[0].end_secs, 8.0);
        assert_eq!(joined[1].text, "something else");
        assert_eq!(
            joined[1].start_secs, 14.0,
            "the new line must carry its own start time, not the first one's"
        );
    }

    /// The case that made the feature look broken. Segments are anchored to regions that
    /// `speech_regions` padded by 0.2 s on each side, so a real 5 s pause reaches this
    /// function looking like 4.6 s. Comparing against a flat `PAUSE_BREAK_SECS` would join
    /// the two halves and the transcript would run on, which is exactly what was reported.
    #[test]
    fn a_five_second_pause_still_breaks_after_vad_padding_eats_into_it() {
        let padding = crate::live::VAD_PADDING_SECS;
        let merged = vec![
            LabeledSegment {
                speaker: "Track A".into(),
                start_secs: 0.0,
                // The region ran 0.2 s past where the speech actually stopped.
                end_secs: 4.0 + padding,
                text: "before the pause".into(),
            },
            LabeledSegment {
                speaker: "Track A".into(),
                // Five seconds of real silence, and the next region began 0.2 s early.
                start_secs: 9.0 - padding,
                end_secs: 11.0,
                text: "after the pause".into(),
            },
        ];

        let measured = merged[1].start_secs - merged[0].end_secs;
        assert!(
            measured < PAUSE_BREAK_SECS,
            "the padded gap ({measured}) should read as shorter than the real 5s pause"
        );
        assert_eq!(
            coalesce(&merged, pause_break_gap()).len(),
            2,
            "a real five second pause must break even though padding shortened the gap"
        );
    }

    #[test]
    fn hallucinated_silence_is_not_speech() {
        // All of these came out of Whisper handed a track nobody spoke on.
        for artefact in [
            ".",
            "...",
            " . ",
            "[BLANK_AUDIO]",
            "(silence)",
            "[Music]",
            "-",
        ] {
            assert!(!is_real_speech(artefact), "{artefact:?} should be rejected");
        }
    }

    #[test]
    fn ordinary_speech_survives_the_filter() {
        for line in ["Hello.", "42", "I think so, yes.", "Music was playing."] {
            assert!(is_real_speech(line), "{line:?} should be kept");
        }
    }

    #[test]
    fn merge_drops_hallucinated_segments() {
        let tracks = vec![TrackTranscript {
            speaker: "Track A".into(),
            segments: vec![
                segment(0.0, 1.0, "."),
                segment(1.0, 2.0, "[BLANK_AUDIO]"),
                segment(2.0, 3.0, "actual words"),
            ],
        }];
        let merged = merge(&tracks);

        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "actual words");
    }

    #[test]
    fn bracketed_annotations_are_not_speech() {
        // Whisper writes non-speech like this, and the set is open-ended.
        for annotation in ["(Music)", "[BLANK_AUDIO]", "(wind blowing)", "[ Silence ]"] {
            assert!(
                !is_real_speech(annotation),
                "{annotation:?} should be rejected"
            );
        }
    }

    #[test]
    fn a_line_that_merely_contains_brackets_is_still_speech() {
        assert!(is_real_speech("I said (roughly) three seconds."));
        assert!(is_real_speech("(Music) was playing when he called."));
    }

    #[test]
    fn a_repeated_leading_phrase_is_trimmed() {
        // The exact case seen in testing: one window ends a phrase, the next repeats it.
        let trimmed = strip_repeated_prefix(
            "consecutive windows",
            "Consecutive windows from the same speaker are joined.",
        );
        assert_eq!(trimmed, "from the same speaker are joined.");
    }

    #[test]
    fn an_entirely_repeated_line_is_emptied() {
        let trimmed = strip_repeated_prefix("consecutive windows", "consecutive windows");
        assert!(trimmed.is_empty());
        assert!(!is_real_speech(&trimmed));
    }

    #[test]
    fn unrelated_lines_are_left_alone() {
        let line = "Something completely different.";
        assert_eq!(strip_repeated_prefix("consecutive windows", line), line);
    }

    #[test]
    fn the_longest_overlap_wins() {
        // "the text" alone also matches, but the whole phrase is the right removal.
        let trimmed =
            strip_repeated_prefix("joined so the text", "so the text reads as a paragraph");
        assert_eq!(trimmed, "reads as a paragraph");
    }

    #[test]
    fn a_looped_phrase_inside_one_line_is_collapsed() {
        // Exactly what came back from a 2.5 second window in testing.
        assert_eq!(
            collapse_repeated_phrases("consecutive windows consecutive windows"),
            "consecutive windows"
        );
    }

    #[test]
    fn a_loop_in_the_middle_of_a_line_is_collapsed() {
        assert_eq!(
            collapse_repeated_phrases("and then the same speaker the same speaker was joined"),
            "and then the same speaker was joined"
        );
    }

    #[test]
    fn a_repeated_single_word_is_left_alone() {
        // These occur in ordinary speech, so collapsing them would corrupt the transcript.
        assert_eq!(
            collapse_repeated_phrases("I said that that was the problem"),
            "I said that that was the problem"
        );
        assert_eq!(collapse_repeated_phrases("no no no"), "no no no");
    }

    #[test]
    fn ordinary_text_passes_through_unchanged() {
        let line = "Live transcription should now appear roughly three seconds behind.";
        assert_eq!(collapse_repeated_phrases(line), line);
    }

    #[test]
    fn repeat_normalization_ignores_case_and_punctuation() {
        assert_eq!(
            normalize_for_repeat("Consecutive windows."),
            normalize_for_repeat("consecutive  windows")
        );
        assert_ne!(
            normalize_for_repeat("consecutive windows"),
            normalize_for_repeat("consecutive window")
        );
    }

    #[test]
    fn srt_timestamps_are_well_formed() {
        assert_eq!(srt_timestamp(0.0), "00:00:00,000");
        assert_eq!(srt_timestamp(3_661.5), "01:01:01,500");
    }
}
