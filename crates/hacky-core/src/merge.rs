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

use serde::{Deserialize, Serialize};

/// A span of transcribed speech, relative to the start of the session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
    /// How sure the model was of this text, from 0 to 1. See [`confidence_of`].
    #[serde(default = "one")]
    pub confidence: f64,
    /// The model's probability that the window held no speech at all. A high value on a
    /// segment with text is the signature of a hallucination.
    #[serde(default)]
    pub no_speech: f64,
    /// The words of `text` with their own timing and confidence, when the pass that
    /// produced the segment had them. Empty for the live preview and for older files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
}

/// One word of a segment, with the model's confidence in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start_secs: f64,
    pub end_secs: f64,
    /// The lowest probability among the tokens the word was assembled from: a word is
    /// only as sure as its least sure piece.
    pub confidence: f64,
}

/// Everything one endpoint produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackTranscript {
    /// The name the user gave this track, used verbatim as the speaker label.
    pub speaker: String,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledSegment {
    pub speaker: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
    #[serde(default = "one")]
    pub confidence: f64,
    #[serde(default)]
    pub no_speech: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
}

/// The confidence a segment written before scores existed is read back with: nothing
/// was known against it, so it is not marked as doubtful.
fn one() -> f64 {
    1.0
}

/// Probabilities below this are treated as this before taking a logarithm, so a token
/// the model gave no probability at all does not turn a whole segment into `-inf`.
const CONFIDENCE_FLOOR: f64 = 1e-9;

/// A segment's confidence from its words: the geometric mean of theirs.
///
/// A geometric rather than arithmetic mean, so one word the model was nearly certain
/// is wrong pulls the whole segment down instead of being averaged away by a run of
/// easy ones. No words at all means nothing is known against the segment, and it
/// scores 1.
/// A block's score and how many words it speaks for, for combining blocks.
///
/// With words, the score is theirs; without, the scalar stands in and counts as one.
fn score_and_weight(confidence: f64, words: &[Word]) -> (f64, f64) {
    if words.is_empty() {
        (confidence, 1.0)
    } else {
        (confidence_of(words), words.len() as f64)
    }
}

pub fn confidence_of(words: &[Word]) -> f64 {
    geometric_mean(words.iter().map(|word| (word.confidence, 1.0)))
}

/// Geometric mean of `(value, weight)` pairs, 1 for an empty sequence.
fn geometric_mean(values: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (sum, weight) = values.fold((0.0, 0.0), |(sum, weight), (value, w)| {
        (
            sum + w * value.clamp(CONFIDENCE_FLOOR, 1.0).ln(),
            weight + w,
        )
    });
    if weight <= 0.0 {
        1.0
    } else {
        (sum / weight).exp()
    }
}

/// One token as the model emitted it, for [`words_from_tokens`].
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub text: String,
    /// A control token — timestamp, end of text — rather than a piece of a word.
    pub special: bool,
    /// The model's probability for this token.
    pub p: f32,
    pub t0_secs: Option<f64>,
    pub t1_secs: Option<f64>,
}

/// Group a segment's tokens into words.
///
/// Whisper's tokens are sub-word pieces, and its own rule for where a word starts is
/// the one used here: at a token whose text begins with a space. A token that is only
/// punctuation belongs to the word before it, because that is where it is printed.
/// Control tokens are skipped rather than scored — the timestamp token that closes
/// every segment is emitted with a probability near one and would flatter every score.
pub fn words_from_tokens(tokens: &[Token]) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();

    for token in tokens.iter().filter(|token| !token.special) {
        let trimmed = token.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let punctuation_only = !trimmed.chars().any(char::is_alphanumeric);
        let starts_word = token.text.starts_with(' ') && !punctuation_only;

        match words.last_mut() {
            Some(word) if !starts_word => {
                word.text.push_str(trimmed);
                word.confidence = word.confidence.min(f64::from(token.p));
                if let Some(t1) = token.t1_secs {
                    word.end_secs = t1;
                }
            }
            _ => words.push(Word {
                text: trimmed.to_string(),
                start_secs: token.t0_secs.unwrap_or(0.0),
                end_secs: token.t1_secs.unwrap_or(0.0),
                confidence: f64::from(token.p),
            }),
        }
    }

    words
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
                        confidence: segment.confidence,
                        no_speech: segment.no_speech,
                        words: segment.words.clone(),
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
                // Each side is folded in as a score and a weight, whether or not it has
                // words: a block with words is scored from them, a block without — a
                // live line, or a file written before scores existed — keeps its scalar,
                // and each is weighted by how many words it stood for, so a long segment
                // is not outvoted by a short one and a wordless one is not dropped.
                let previous_side = score_and_weight(previous.confidence, &previous.words);
                let segment_side = score_and_weight(segment.confidence, &segment.words);
                previous.words.extend(segment.words.iter().cloned());
                previous.confidence = geometric_mean([previous_side, segment_side].into_iter());
                previous.no_speech = previous.no_speech.max(segment.no_speech);
            }
            _ => out.push(segment.clone()),
        }
    }

    out
}

/// The kinds of thing the tone pass can report hearing.
///
/// One variant today. It is a field rather than an implied fact so a reader can switch
/// on it, and so adding a kind later does not change the shape of what is already written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Laughter,
}

/// Laughing, heard on one track, at a time.
///
/// The speaker is the track it was captured from, not a guess about who made the sound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaughEvent {
    pub speaker: String,
    pub event: EventKind,
    pub start_secs: f64,
    pub end_secs: f64,
    /// Highest window score across the event, from 0 to 1.
    pub peak: f32,
    /// Which laugh class scored highest.
    pub class: crate::tone::LaughClass,
}

/// Laughing that overlapped this track's own speech.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaughOverlap {
    pub from_secs: f64,
    pub to_secs: f64,
    pub peak: f32,
}

/// What the tone pass noticed about a line, as opposed to about the track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneNote {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laughing_while_speaking: Option<LaughOverlap>,
}

/// One thing in a transcript: something said, or something heard.
///
/// Untagged on purpose, so a reader that does not care about events sees the same
/// segment objects it always saw. The two variants are told apart by their required
/// fields: speech has `text` and an event has `event`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Entry {
    Speech {
        #[serde(flatten)]
        segment: LabeledSegment,
        /// Set when this track was laughing while this line was being said.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<ToneNote>,
        /// Laughter on *other* tracks that started shortly after this line ended.
        /// A convenience copy; the event's own entry in the stream is the record.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        reactions: Vec<LaughEvent>,
    },
    Event(LaughEvent),
}

impl Entry {
    pub fn start_secs(&self) -> f64 {
        match self {
            Self::Speech { segment, .. } => segment.start_secs,
            Self::Event(event) => event.start_secs,
        }
    }

    pub fn speaker(&self) -> &str {
        match self {
            Self::Speech { segment, .. } => &segment.speaker,
            Self::Event(event) => &event.speaker,
        }
    }
}

/// What the numbers in this file mean, written into the file itself.
///
/// A transcript outlives whatever anyone remembers about how it was made, and a laugh
/// event is easy to over-read: most laughter does not follow anything funny, and the
/// quiet half of it is never detected at all. Both facts travel with the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Legend {
    pub laughter: String,
    /// Absent when nothing in the file lists reactions. A legend is a description of what
    /// is here, so describing a field that was never written would be its own small lie.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reactions: Option<String>,
}

impl Legend {
    /// The wording shipped with a transcript, for the threshold the pass actually ran at.
    ///
    /// The measured figures in `research/tone/README.md` were measured at
    /// [`crate::tone::DEFAULT_THRESHOLD`] and describe that threshold alone. Quoting them
    /// beside a different one would be the legend doing the exact thing it exists to
    /// prevent, so a run at any other threshold says so instead of borrowing the numbers.
    pub fn for_threshold(threshold: f32) -> Self {
        let measured = if threshold == crate::tone::DEFAULT_THRESHOLD {
            "Measured against a public annotated corpus: about 0.99 precision, about 0.86 recall \
             on laughs of three seconds or longer, and much lower on shorter ones — quiet \
             chuckles and breath-laughs are missed entirely. Absence of an event is therefore \
             weak evidence."
                .to_string()
        } else {
            format!(
                "This threshold was set by hand and has not been measured. At the default of \
                 {default}, the same detector scored about 0.99 precision and about 0.86 recall \
                 on laughs of three seconds or longer against a public annotated corpus; a lower \
                 threshold finds more short laughs and more sounds that were not laughter, a \
                 higher one finds fewer of both. Neither figure describes the events in this \
                 file. Absence of an event is weak evidence either way.",
                default = crate::tone::DEFAULT_THRESHOLD,
            )
        };
        Self {
            laughter: format!(
                "Laugh events come from an audio tagger (zipformer-small, {window} s windows, \
                 threshold {threshold}) run over each track separately, so the track label on an \
                 event says where it was captured, not who it sounded like. {measured} \
                 Published work puts laughter that follows humour at under a fifth of all \
                 laughter, so an event is acoustic evidence, not a verdict about what was said.",
                window = crate::tone::WINDOW_SECS,
            ),
            reactions: Some(format!(
                "A laugh on another track is listed under the line it most plausibly followed: \
                 the last line to end that was already under way when the laugh began and had \
                 not finished more than {lookback} s before it, so laughter over the end of a \
                 line counts. Each laugh is listed under at most one line. This is clock \
                 arithmetic and nothing else — whether the laugh had anything to do with the \
                 line is the reader's call.",
                lookback = crate::tone::DEFAULT_REACTION_LOOKBACK_SECS,
            )),
        }
    }

    /// The same legend, minus the clause about reactions.
    ///
    /// For a rendering that carries the events but not the copies listed under a line —
    /// the window's export, which never had them.
    pub fn without_reactions(mut self) -> Self {
        self.reactions = None;
        self
    }
}

/// A transcript that has been through the tone pass.
///
/// Only written when the pass actually ran. A legend describing a pass that did not
/// happen would be worse than no legend, so a transcript without events keeps the plain
/// array of segments it has always been.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptDocument {
    pub legend: Legend,
    pub segments: Vec<Entry>,
}

/// Either shape a transcript file can have.
#[derive(Deserialize)]
#[serde(untagged)]
enum AnyTranscript {
    WithEvents(TranscriptDocument),
    SpeechOnly(Vec<Entry>),
}

/// Read a transcript written by any version of this program.
///
/// Files written before the tone pass existed are a bare array of segments; files
/// written by a run that had events are an object with a legend. Both come back as
/// entries, so a reader never has to know which it was handed.
pub fn parse_transcript(json: &str) -> serde_json::Result<(Option<Legend>, Vec<Entry>)> {
    Ok(match serde_json::from_str::<AnyTranscript>(json)? {
        AnyTranscript::WithEvents(document) => (Some(document.legend), document.segments),
        AnyTranscript::SpeechOnly(entries) => (None, entries),
    })
}

/// How much of a head start a line may have on the laugh and still be the line it answers.
///
/// A laugh that begins a fraction before the line it responds to is a timing artefact, not
/// a reply to something not yet said. Matches the slack in `research/tone/report.py`.
const REACTION_SLACK_SECS: f64 = 0.5;

/// Interleave speech and laugh events onto one ordered list.
///
/// Every event appears in the stream in its own right. Two conveniences are layered on
/// top for a reader working line by line: laughter that overlapped a line on the *same*
/// track is noted on that line, and laughter on *another* track is copied under the line
/// it most plausibly followed. Both are mechanical — overlap and elapsed time — and the
/// legend says so.
///
/// The reaction rule is the one from `research/tone/report.py`, and the part worth
/// stating is that a laugh which *overlaps* the end of a line still counts. Requiring the
/// line to have finished first drops the most ordinary case there is: laughing over the
/// last few words of what someone said. Each laugh is attached to at most one line — the
/// latest-ending one that qualifies — so a single laugh cannot appear under several.
pub fn with_events(
    segments: Vec<LabeledSegment>,
    events: Vec<LaughEvent>,
    lookback_secs: f64,
) -> Vec<Entry> {
    // For each event, the line it is a reaction to: on another track, already under way
    // when the laugh began, and not finished more than `lookback_secs` before it. Of
    // those, the one that ended last.
    let reacted_to: Vec<Option<usize>> = events
        .iter()
        .map(|event| {
            segments
                .iter()
                .enumerate()
                .filter(|(_, segment)| {
                    segment.speaker != event.speaker
                        && segment.end_secs >= event.start_secs - lookback_secs
                        && segment.start_secs <= event.start_secs + REACTION_SLACK_SECS
                })
                .max_by(|(_, a), (_, b)| a.end_secs.total_cmp(&b.end_secs))
                .map(|(index, _)| index)
        })
        .collect();

    let mut entries: Vec<Entry> = segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| {
            // Laughing on this track while this line was being said.
            let overlap = events
                .iter()
                .filter(|event| {
                    event.speaker == segment.speaker
                        && event.start_secs < segment.end_secs
                        && event.end_secs > segment.start_secs
                })
                .max_by(|a, b| a.peak.total_cmp(&b.peak))
                .map(|event| LaughOverlap {
                    from_secs: event.start_secs,
                    to_secs: event.end_secs,
                    peak: event.peak,
                });

            // Laughing on another track that this line is the best candidate for.
            let reactions: Vec<LaughEvent> = events
                .iter()
                .zip(&reacted_to)
                .filter(|(_, target)| **target == Some(index))
                .map(|(event, _)| event.clone())
                .collect();

            Entry::Speech {
                segment,
                tone: overlap.map(|overlap| ToneNote {
                    laughing_while_speaking: Some(overlap),
                }),
                reactions,
            }
        })
        .collect();

    entries.extend(events.into_iter().map(Entry::Event));
    // Stable, so a line and an event that begin at the same instant keep the order they
    // were added in: the line first, then what was heard over it.
    entries.sort_by(|a, b| a.start_secs().total_cmp(&b.start_secs()));
    entries
}

/// Rename a track everywhere its name appears in a transcript.
///
/// A track label turns up in four places once there are events: on a line, on an event,
/// and on the copies of events listed under a line. Renaming lives here so a caller
/// cannot know about three of them and miss the fourth.
pub fn rename_speaker(entries: &mut [Entry], from: &str, to: &str) {
    let rename = |name: &mut String| {
        if name == from {
            *name = to.to_string();
        }
    };
    for entry in entries {
        match entry {
            Entry::Speech {
                segment, reactions, ..
            } => {
                rename(&mut segment.speaker);
                for reaction in reactions {
                    rename(&mut reaction.speaker);
                }
            }
            Entry::Event(event) => rename(&mut event.speaker),
        }
    }
}

/// Render entries as Markdown, with events on their own line.
pub fn entries_to_markdown(entries: &[Entry], title: &str) -> String {
    let mut out = format!("# {title}\n\n");
    for entry in entries {
        match entry {
            Entry::Speech { segment, .. } => out.push_str(&format!(
                "**{}** [{}]\n\n{}\n\n",
                segment.speaker,
                timestamp(segment.start_secs),
                segment.text
            )),
            Entry::Event(event) => out.push_str(&format!(
                "*{} laughs [{}] ({:.2})*\n\n",
                event.speaker,
                timestamp(event.start_secs),
                event.peak
            )),
        }
    }
    out
}

/// Render a transcript that has events, as JSON with its legend.
pub fn entries_to_json(entries: &[Entry], legend: Legend) -> serde_json::Result<String> {
    serde_json::to_string_pretty(&TranscriptDocument {
        legend,
        segments: entries.to_vec(),
    })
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

/// A transcript file format: the one place its names, extension and writer are known,
/// so the command line and the window cannot drift apart on any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptFormat {
    Markdown,
    Srt,
    Json,
}

impl TranscriptFormat {
    /// Every spelling accepted on the command line and from the window.
    pub const NAMES: [&'static str; 4] = ["markdown", "md", "srt", "json"];

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "markdown" | "md" => Some(Self::Markdown),
            "srt" => Some(Self::Srt),
            "json" => Some(Self::Json),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Srt => "srt",
            Self::Json => "json",
        }
    }

    /// Render the segments. `title` is only used by Markdown.
    pub fn render(self, segments: &[LabeledSegment], title: &str) -> serde_json::Result<String> {
        Ok(match self {
            Self::Markdown => to_markdown(segments, title),
            Self::Srt => to_srt(segments),
            Self::Json => to_json(segments)?,
        })
    }

    /// Render a transcript that has been through the tone pass.
    ///
    /// Subtitles stay speech only: a subtitle track exists to be read along with the
    /// audio, and the audio already contains the laughing.
    pub fn render_entries(
        self,
        entries: &[Entry],
        title: &str,
        legend: &Legend,
    ) -> serde_json::Result<String> {
        Ok(match self {
            Self::Markdown => entries_to_markdown(entries, title),
            Self::Srt => {
                let speech: Vec<LabeledSegment> = entries
                    .iter()
                    .filter_map(|entry| match entry {
                        Entry::Speech { segment, .. } => Some(segment.clone()),
                        Entry::Event(_) => None,
                    })
                    .collect();
                to_srt(&speech)
            }
            Self::Json => entries_to_json(entries, legend.clone())?,
        })
    }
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
            confidence: 1.0,
            no_speech: 0.0,
            words: Vec::new(),
        }
    }

    fn labeled(speaker: &str, start: f64, end: f64, text: &str) -> LabeledSegment {
        LabeledSegment {
            speaker: speaker.to_string(),
            start_secs: start,
            end_secs: end,
            text: text.to_string(),
            confidence: 1.0,
            no_speech: 0.0,
            words: Vec::new(),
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
            labeled("Track A", 0.0, 4.0, "alpha bravo"),
            labeled("Track B", 3.0, 5.5, "charlie delta"),
            labeled("Track A", 6.0, 8.0, "echo foxtrot"),
        ];

        let joined = coalesce(&merged, 1.5);
        assert_eq!(joined.len(), 3);
        assert_eq!(joined[1].speaker, "Track B");
    }

    #[test]
    fn coalesce_joins_the_same_track_across_small_gaps() {
        let merged = vec![
            labeled("Track A", 0.0, 2.0, "first part"),
            labeled("Track A", 2.2, 4.0, "second part"),
            labeled("Track B", 4.5, 5.0, "charlie"),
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
            labeled("Track A", 0.0, 2.0, "a"),
            labeled("Track A", 30.0, 31.0, "b"),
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
            labeled("Track A", 0.0, 4.0, "alpha"),
            // Two seconds later: still the same thought, so still one paragraph.
            labeled("Track A", 6.0, 8.0, "carrying on"),
            // Six seconds after that: a real pause, so a new line and a new timestamp.
            labeled("Track A", 14.0, 16.0, "something else"),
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
            // The region ran 0.2 s past where the speech actually stopped.
            labeled("Track A", 0.0, 4.0 + padding, "before the pause"),
            // Five seconds of real silence, and the next region began 0.2 s early.
            labeled("Track A", 9.0 - padding, 11.0, "after the pause"),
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

    fn token(text: &str, p: f32, t0: f64, t1: f64) -> Token {
        Token {
            text: text.to_string(),
            special: false,
            p,
            t0_secs: Some(t0),
            t1_secs: Some(t1),
        }
    }

    fn special(text: &str) -> Token {
        Token {
            text: text.to_string(),
            special: true,
            p: 1.0,
            t0_secs: None,
            t1_secs: None,
        }
    }

    fn word(text: &str, confidence: f64) -> Word {
        Word {
            text: text.to_string(),
            start_secs: 0.0,
            end_secs: 0.0,
            confidence,
        }
    }

    #[test]
    fn tokens_are_grouped_into_words_at_leading_spaces() {
        // "hello wonderful world." as whisper emits it: a word split into pieces, and the
        // full stop as a token of its own.
        let tokens = [
            special("<|0.00|>"),
            token(" hello", 0.9, 0.0, 0.3),
            token(" wonder", 0.8, 0.3, 0.6),
            token("ful", 0.4, 0.6, 0.8),
            token(" world", 0.95, 0.8, 1.1),
            token(".", 0.99, 1.1, 1.2),
            special("<|1.20|>"),
        ];

        let words = words_from_tokens(&tokens);

        let texts: Vec<&str> = words.iter().map(|word| word.text.as_str()).collect();
        assert_eq!(texts, ["hello", "wonderful", "world."]);
        // The weakest piece sets the word's confidence, and the pieces' timing spans it.
        assert!((words[1].confidence - 0.4).abs() < 1e-6);
        assert_eq!(words[1].start_secs, 0.3);
        assert_eq!(words[1].end_secs, 0.8);
        // Punctuation joins the word before it and can only lower its score, never raise.
        assert!((words[2].confidence - 0.95).abs() < 1e-6);
        assert_eq!(words[2].end_secs, 1.2);
        assert!((words[0].confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn control_tokens_and_blanks_are_not_words() {
        let tokens = [
            special("<|en|>"),
            token("   ", 0.1, 0.0, 0.0),
            token(" only", 0.7, 0.0, 0.5),
            special("<|endoftext|>"),
        ];
        let words = words_from_tokens(&tokens);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "only");
        assert!((words[0].confidence - 0.7).abs() < 1e-6);
    }

    #[test]
    fn segment_confidence_is_the_geometric_mean_of_its_words() {
        assert_eq!(confidence_of(&[]), 1.0);
        let words = [word("a", 0.25), word("b", 1.0)];
        assert!((confidence_of(&words) - 0.5).abs() < 1e-9);
        // A word the model gave no probability at all still yields a number, not -inf.
        let floored = confidence_of(&[word("a", 0.0), word("b", 1.0)]);
        assert!(floored > 0.0 && floored < 0.001, "got {floored}");
    }

    #[test]
    fn coalesce_carries_words_and_rescores_the_joined_block() {
        let mut first = labeled("Track A", 0.0, 2.0, "first part");
        first.words = vec![word("first", 0.9), word("part", 0.9)];
        first.confidence = confidence_of(&first.words);
        first.no_speech = 0.1;
        let mut second = labeled("Track A", 2.2, 4.0, "second part");
        second.words = vec![word("second", 0.3), word("part", 0.9)];
        second.confidence = confidence_of(&second.words);
        second.no_speech = 0.4;

        let joined = coalesce(&[first, second], 1.0);

        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].words.len(), 4);
        let expected = confidence_of(&joined[0].words);
        assert!((joined[0].confidence - expected).abs() < 1e-12);
        assert!(
            joined[0].confidence < 0.9,
            "the weak word must pull the block down"
        );
        assert_eq!(joined[0].no_speech, 0.4);
    }

    #[test]
    fn coalesce_without_words_weights_the_scalar_scores_equally() {
        let mut first = labeled("Track A", 0.0, 2.0, "first");
        first.confidence = 0.25;
        let mut second = labeled("Track A", 2.2, 4.0, "second");
        second.confidence = 1.0;

        let joined = coalesce(&[first, second], 1.0);

        assert_eq!(joined.len(), 1);
        assert!(joined[0].words.is_empty());
        assert!((joined[0].confidence - 0.5).abs() < 1e-9);
    }

    fn laugh(speaker: &str, start: f64, end: f64, peak: f32) -> LaughEvent {
        LaughEvent {
            speaker: speaker.to_string(),
            event: EventKind::Laughter,
            start_secs: start,
            end_secs: end,
            peak,
            class: crate::tone::LaughClass::Laughter,
        }
    }

    #[test]
    fn events_and_speech_interleave_by_time() {
        let entries = with_events(
            vec![
                labeled("Track A", 0.0, 2.0, "alpha"),
                labeled("Track A", 10.0, 11.0, "bravo"),
            ],
            vec![laugh("Track B", 5.0, 6.0, 0.5)],
            3.0,
        );
        let order: Vec<_> = entries.iter().map(|e| e.start_secs()).collect();
        assert_eq!(order, vec![0.0, 5.0, 10.0]);
        assert!(matches!(entries[1], Entry::Event(_)));
    }

    #[test]
    fn a_laugh_just_after_a_line_is_listed_under_it() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 3.0, 4.0, 0.6)],
            3.0,
        );
        let Entry::Speech { reactions, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        assert_eq!(reactions.len(), 1);
        assert_eq!(reactions[0].speaker, "Track B");
    }

    #[test]
    fn a_laugh_over_the_end_of_a_line_is_still_a_reaction_to_it() {
        // The ordinary case: laughing before the other track has quite finished. An
        // earlier rule required the line to have ended first and dropped all of these.
        let entries = with_events(
            vec![labeled("Track A", 0.0, 5.0, "alpha")],
            vec![laugh("Track B", 4.0, 6.0, 0.6)],
            3.0,
        );
        let Entry::Speech { reactions, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        assert_eq!(reactions.len(), 1, "laughter over the end of a line counts");
    }

    #[test]
    fn a_laugh_before_a_line_has_begun_is_not_a_reaction_to_it() {
        let entries = with_events(
            vec![labeled("Track A", 10.0, 12.0, "alpha")],
            vec![laugh("Track B", 1.0, 2.0, 0.6)],
            3.0,
        );
        // The laugh comes first in time, so the line is not the first entry.
        let reactions = entries
            .iter()
            .find_map(|entry| match entry {
                Entry::Speech { reactions, .. } => Some(reactions),
                Entry::Event(_) => None,
            })
            .expect("a speech entry");
        assert!(
            reactions.is_empty(),
            "a laugh cannot answer what was not said yet"
        );
    }

    #[test]
    fn a_laugh_is_listed_under_only_one_line() {
        // Two lines on the other track both qualify; the later-ending one wins, and the
        // laugh must not be duplicated under both.
        let entries = with_events(
            vec![
                labeled("Track A", 0.0, 4.0, "alpha"),
                labeled("Track A", 4.0, 6.0, "bravo"),
            ],
            vec![laugh("Track B", 6.5, 7.0, 0.6)],
            3.0,
        );
        let counts: Vec<usize> = entries
            .iter()
            .filter_map(|e| match e {
                Entry::Speech { reactions, .. } => Some(reactions.len()),
                Entry::Event(_) => None,
            })
            .collect();
        assert_eq!(counts, vec![0, 1], "only the line that ended last gets it");
    }

    #[test]
    fn a_laugh_long_after_a_line_is_not_listed_under_it() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 30.0, 31.0, 0.6)],
            3.0,
        );
        let Entry::Speech { reactions, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        assert!(reactions.is_empty());
    }

    #[test]
    fn a_track_does_not_react_to_itself() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track A", 2.5, 3.0, 0.6)],
            3.0,
        );
        let Entry::Speech {
            reactions, tone, ..
        } = &entries[0]
        else {
            panic!("expected speech first");
        };
        assert!(reactions.is_empty(), "own laughter is not a reaction");
        assert!(tone.is_none(), "it did not overlap the line either");
    }

    #[test]
    fn laughing_over_your_own_line_is_noted_on_it() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 5.0, "alpha")],
            vec![laugh("Track A", 4.0, 6.0, 0.42)],
            3.0,
        );
        let Entry::Speech { tone, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        let overlap = tone
            .as_ref()
            .unwrap()
            .laughing_while_speaking
            .as_ref()
            .unwrap();
        assert_eq!(overlap.from_secs, 4.0);
        assert_eq!(overlap.peak, 0.42);
    }

    #[test]
    fn the_loudest_overlapping_laugh_is_the_one_noted() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 10.0, "alpha")],
            vec![
                laugh("Track A", 1.0, 2.0, 0.2),
                laugh("Track A", 5.0, 6.0, 0.9),
            ],
            3.0,
        );
        let Entry::Speech { tone, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        assert_eq!(
            tone.as_ref()
                .unwrap()
                .laughing_while_speaking
                .as_ref()
                .unwrap()
                .peak,
            0.9
        );
    }

    #[test]
    fn every_event_is_in_the_stream_even_when_also_noted_on_a_line() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 5.0, "alpha")],
            vec![laugh("Track A", 1.0, 2.0, 0.5)],
            3.0,
        );
        assert_eq!(
            entries
                .iter()
                .filter(|e| matches!(e, Entry::Event(_)))
                .count(),
            1
        );
    }

    #[test]
    fn renaming_a_track_reaches_events_and_reaction_copies() {
        // Renaming used to read a transcript as a plain list of lines, which a file with
        // events will not parse as at all, and which would have left an event carrying
        // the old track name even if it had.
        let mut entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 2.5, 3.5, 0.7)],
            3.0,
        );
        rename_speaker(&mut entries, "Track B", "Track Bravo");

        let Entry::Speech { reactions, .. } = &entries[0] else {
            panic!("expected speech first");
        };
        assert_eq!(
            reactions[0].speaker, "Track Bravo",
            "the copy under the line"
        );
        assert_eq!(entries[1].speaker(), "Track Bravo", "the event itself");
    }

    #[test]
    fn a_transcript_with_events_survives_being_read_and_written_again() {
        // What renaming does: read the file, change a name, write it back.
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 2.5, 3.5, 0.7)],
            3.0,
        );
        let legend = Legend::for_threshold(crate::tone::DEFAULT_THRESHOLD);
        let json = entries_to_json(&entries, legend).unwrap();

        let (legend, mut read_back) = parse_transcript(&json).unwrap();
        rename_speaker(&mut read_back, "Track A", "Track Alpha");
        let rewritten = entries_to_json(&read_back, legend.unwrap()).unwrap();

        let (legend, again) = parse_transcript(&rewritten).unwrap();
        assert!(legend.is_some(), "the legend survives a rewrite");
        assert_eq!(again.len(), entries.len(), "and so does every entry");
        assert_eq!(again[0].speaker(), "Track Alpha");
    }

    #[test]
    fn a_transcript_with_events_round_trips() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 2.5, 3.5, 0.7)],
            3.0,
        );
        let legend = Legend::for_threshold(crate::tone::DEFAULT_THRESHOLD);
        let json = entries_to_json(&entries, legend.clone()).unwrap();
        let (read_legend, back) = parse_transcript(&json).unwrap();
        assert_eq!(read_legend.as_ref(), Some(&legend));
        assert_eq!(back, entries);
    }

    #[test]
    fn a_transcript_written_before_events_existed_still_reads() {
        // Exactly what older runs wrote: a bare array, no legend, no event fields.
        let old = r#"[
            {"speaker":"Track A","start_secs":0.0,"end_secs":2.0,"text":"alpha",
             "confidence":0.9,"no_speech":0.01}
        ]"#;
        let (legend, entries) = parse_transcript(old).unwrap();
        assert!(legend.is_none(), "no pass ran, so no legend is claimed");
        assert_eq!(entries.len(), 1);
        let Entry::Speech {
            segment,
            tone,
            reactions,
        } = &entries[0]
        else {
            panic!("expected speech");
        };
        assert_eq!(segment.text, "alpha");
        assert!(tone.is_none());
        assert!(reactions.is_empty());
    }

    #[test]
    fn speech_without_events_serialises_exactly_as_it_used_to() {
        // A reader that never heard of the tone pass must see no new fields.
        let entries = with_events(vec![labeled("Track A", 0.0, 2.0, "alpha")], vec![], 3.0);
        let json = serde_json::to_string(&entries).unwrap();
        assert!(!json.contains("tone"), "{json}");
        assert!(!json.contains("reactions"), "{json}");
        let plain = to_json(&[labeled("Track A", 0.0, 2.0, "alpha")]).unwrap();
        let (a, b): (serde_json::Value, serde_json::Value) = (
            serde_json::from_str(&json).unwrap(),
            serde_json::from_str(&plain).unwrap(),
        );
        assert_eq!(a, b);
    }

    #[test]
    fn an_event_serialises_with_its_kind_and_class() {
        let json = serde_json::to_string(&Entry::Event(laugh("Track B", 1.0, 2.0, 0.8))).unwrap();
        assert!(json.contains(r#""event":"laughter""#), "{json}");
        assert!(json.contains(r#""class":"laughter""#), "{json}");
    }

    #[test]
    fn markdown_puts_events_in_line_with_the_speech() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 3.0, 4.0, 0.75)],
            3.0,
        );
        let markdown = entries_to_markdown(&entries, "Session");
        assert!(markdown.contains("**Track A**"), "{markdown}");
        assert!(markdown.contains("*Track B laughs"), "{markdown}");
        assert!(markdown.find("**Track A**") < markdown.find("*Track B laughs"));
    }

    #[test]
    fn subtitles_leave_events_out() {
        let entries = with_events(
            vec![labeled("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 3.0, 4.0, 0.75)],
            3.0,
        );
        let legend = Legend::for_threshold(0.15);
        let srt = TranscriptFormat::Srt
            .render_entries(&entries, "Session", &legend)
            .unwrap();
        assert!(srt.contains("alpha"));
        assert!(!srt.to_lowercase().contains("laugh"), "{srt}");
    }

    #[test]
    fn the_legend_carries_both_things_a_reader_can_get_wrong() {
        let legend = Legend::for_threshold(crate::tone::DEFAULT_THRESHOLD);
        // That most laughter is not about humour, and that quiet laughter is missed.
        assert!(legend.laughter.contains("under a fifth"));
        assert!(legend.laughter.contains("missed entirely"));
        assert!(legend.reactions.as_ref().unwrap().contains("reader's call"));
        assert!(
            legend.clone().without_reactions().reactions.is_none(),
            "a rendering with no reaction copies must not describe them"
        );
    }

    #[test]
    fn labeled_segments_round_trip_through_json() {
        let mut segment = labeled("Track A", 1.5, 3.0, "hello there");
        segment.confidence = 0.75;
        segment.no_speech = 0.05;
        segment.words = vec![word("hello", 0.8), word("there", 0.75)];

        let json = to_json(std::slice::from_ref(&segment)).unwrap();
        let back: Vec<LabeledSegment> = serde_json::from_str(&json).unwrap();

        assert_eq!(back, vec![segment]);
    }

    #[test]
    fn transcripts_written_before_scores_existed_still_load() {
        // The shape the CLI wrote before confidence was recorded.
        let json = r#"[{"speaker":"Track A","start_secs":0.0,"end_secs":1.0,"text":"old"}]"#;
        let back: Vec<LabeledSegment> = serde_json::from_str(json).unwrap();

        assert_eq!(back.len(), 1);
        assert_eq!(back[0].confidence, 1.0);
        assert_eq!(back[0].no_speech, 0.0);
        assert!(back[0].words.is_empty());
    }

    #[test]
    fn empty_word_lists_are_left_out_of_the_json() {
        let json = to_json(&[labeled("Track A", 0.0, 1.0, "plain")]).unwrap();
        assert!(!json.contains("\"words\""));
        assert!(json.contains("\"confidence\": 1.0"));
    }
}

/// Bytes of a text token that has not decoded to a string yet.
///
/// Whisper's vocabulary is byte-level: a token can hold half of a multi-byte character,
/// and the other half arrives in the next one. This gathers them until the bytes are a
/// string, and keeps the lowest probability and the outer timestamps of the pieces.
#[derive(Default)]
pub struct PendingToken {
    bytes: Vec<u8>,
    p: Option<f32>,
    t0_secs: Option<f64>,
    t1_secs: Option<f64>,
}

impl PendingToken {
    pub fn push(&mut self, bytes: &[u8], p: f32, t0_secs: Option<f64>, t1_secs: Option<f64>) {
        self.bytes.extend_from_slice(bytes);
        self.p = Some(self.p.map_or(p, |current| current.min(p)));
        self.t0_secs = self.t0_secs.or(t0_secs);
        self.t1_secs = t1_secs.or(self.t1_secs);
    }

    /// The gathered token, if its bytes decode.
    pub fn take_if_complete(&mut self) -> Option<Token> {
        if self.bytes.is_empty() || std::str::from_utf8(&self.bytes).is_err() {
            return None;
        }
        self.take()
    }

    /// The gathered token as it stands, decoded leniently. For the end of a segment,
    /// where nothing more is coming.
    pub fn take(&mut self) -> Option<Token> {
        if self.bytes.is_empty() {
            return None;
        }
        let token = Token {
            text: String::from_utf8_lossy(&self.bytes).into_owned(),
            special: false,
            p: self.p.unwrap_or(1.0),
            t0_secs: self.t0_secs,
            t1_secs: self.t1_secs,
        };
        *self = Self::default();
        Some(token)
    }
}

#[cfg(test)]
mod pending_token_tests {
    use super::*;

    #[test]
    fn a_character_split_across_tokens_becomes_one_token() {
        // "é" is 0xC3 0xA9; whisper can emit the two bytes as two tokens.
        let mut pending = PendingToken::default();
        pending.push(b" caf", 0.9, Some(1.0), Some(1.2));
        let first = pending.take_if_complete().expect("ascii decodes at once");
        assert_eq!(first.text, " caf");
        assert_eq!(first.p, 0.9);

        pending.push(&[0xC3], 0.8, Some(1.2), Some(1.3));
        assert!(
            pending.take_if_complete().is_none(),
            "half a character is not a token"
        );
        pending.push(&[0xA9], 0.6, None, Some(1.4));
        let joined = pending
            .take_if_complete()
            .expect("the second byte completes it");
        assert_eq!(joined.text, "é");
        assert_eq!(joined.p, 0.6, "the weakest piece scores the character");
        assert_eq!(joined.t0_secs, Some(1.2));
        assert_eq!(joined.t1_secs, Some(1.4));
        assert!(!joined.special);
    }

    #[test]
    fn a_trailing_partial_is_taken_leniently() {
        let mut pending = PendingToken::default();
        pending.push(&[0xC3], 0.5, None, None);
        let token = pending.take().expect("something was pending");
        assert_eq!(token.text, "\u{FFFD}");
        assert!(pending.take().is_none(), "taking empties it");
    }
}
