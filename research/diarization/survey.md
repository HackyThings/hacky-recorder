# Beyond clustering: what else can tell speakers apart on one track

A literature and model-zoo survey, written 2026-08-31, the same day as the measurements in
[README.md](README.md). That file records what was measured here; this one records what
the field has measured, filtered by one question: **what could run locally, on CPU, through
ONNX, on Windows, under a licence this repository can ship** — and what each option is
documented to buy against the failure the measurement found.

The measured verdict was: clustering a track into anonymous voices is declined (2.0–29.5%
confusion on two speakers with identical settings, three or more never usable, 56 voices
found where there were 2, no signal in the output of which case you are in); recognition
against a stored voice sample is approved for one more spike, gated on what happens to a
speaker who was never enrolled. Nothing below overturns that. Several things below explain
it, and two of them change how the spike should be measured.

Every number carries a link. Where a figure came only from a search snippet rather than the
paper, it says so. Sizes are the ONNX files as sherpa-onnx ships them unless stated.

## 1. The short version

1. **The 56-cluster failure has a mechanical cause.** sherpa-onnx's fast clustering is
   *complete-linkage* agglomerative clustering with no minimum cluster size and no fallback
   when a chunk has too little clean speech. Complete linkage merges two clusters only if the
   *worst* pair across them is within threshold, so one poor short embedding blocks a merge
   forever. pyannote 3.1 uses centroid linkage with `min_cluster_size: 12`; pyannote 4's
   community-1 dropped AHC for VBx. The measured margin of +0.58 on 90 s averages says
   nothing about the minimum pairwise similarity across ~1,000 short vectors, which is what
   complete linkage tests. (§2.3, §5)
2. **Same-sex pairs are a documented failure mode, but a small one.** Every published
   embedding model pays a 2.1–2.7× EER penalty on same-gender trials (VoxCeleb1-H), and the
   one factorial diarization study found female–female 3.49 vs mixed 2.83 DER under AHC — a
   penalty that vanished after HMM resegmentation. A ~2.5× penalty on a 1–2% EER cannot
   produce 29.5% confusion by itself. The Btr001 failure is clustering dynamics compounding a
   real but modest embedding weakness. (§8)
3. **No end-to-end diarizer ships in sherpa-onnx, and none is coming.** The only Sortformer
   trace is an unanswered feature request. Sortformer v2 is CC-BY-4.0 and runs on CPU through
   NVIDIA's own ggml port or a community ONNX export, but it is capped at four speakers, does
   not infer the count, and is 470–490 MB. pyannote community-1 (CC-BY-4.0, ~32 MB ONNX,
   VBx) is the realistic upgrade path, and it exists as a Rust pipeline already. (§4)
4. **The enrollment route this recorder was going to take is the only enrollment route
   that exists as ONNX.** Target-speaker VAD, Personal VAD, speaker-conditioned EEND and
   S2SND either take all speakers' profiles from a clustering pass (the failed step) or have
   no public weights. Per-segment verification against an averaged enrolled embedding is what
   sherpa-onnx's `SpeakerEmbeddingManager` implements, and the literature on open-set
   rejection, enrollment length and cross-day drift is enough to design the gate. (§3)
5. **Text cannot label anyone; it can correct labels, and only when trained or gated.**
   Every zero-shot LLM attempt on raw diarized text made the result worse (PaLM 2-S,
   Mistral-7B, Qwen2.5-7B, GPT-4 zero-shot). The one local-runnable measured system is
   DiarizationLM-8B (4.9 GB GGUF, Llama 3 licence), 38% relative WDER gain on two-speaker
   English telephone speech and 14% off-domain. (§6)
6. **A client-side mix carries per-source channel signatures, and nobody has used
   them.** Where the application rendering to an output endpoint decodes and mixes each
   remote source itself, each source's Opus bandwidth, DTX behaviour and noise floor reach
   the loopback tap intact; where the mix happens on a server it is still linear, so mic
   response, room and suppressor residue still ride on each speaker's segments. Device identification from the noise floor alone reaches 98% over 14
   devices in clean conditions. No diarization paper uses any of it. It is cheap to measure
   on this recorder's own output-endpoint tracks. (§7)
7. **The speaker count remains uninferable by anything available.** The best published
   exact-count rates are about 70% (pyannoteAI precision-2, API only; VBx on VoxConverse
   147/216). That is a third of recordings wrong. (§4, §5)
8. **The WeSpeaker licence question is answered**: CC BY 4.0, per WeSpeaker's own statement
   that pretrained models follow their dataset's licence. And the Rust binding this repo
   pins (`sherpa-rs-sys` 0.6.8 → sherpa-onnx v1.12.15) was archived on 2026-06-06 in favour
   of the official `sherpa-onnx` crate (1.13.6, Apache-2.0). (§2.1, §2.5)

## 2. What the runtime already has

### 2.1 The binding

`sherpa-rs-sys` 0.6.8 (2025-10-05, MIT) pins prebuilt sherpa-onnx **v1.12.15**
([dist.json](https://raw.githubusercontent.com/thewh1teagle/sherpa-rs/main/crates/sherpa-rs-sys/dist.json)).
The repository was **archived 2026-06-06** and its README points to the official crate
([GitHub](https://github.com/thewh1teagle/sherpa-rs)). The official `sherpa-onnx` /
`sherpa-onnx-sys` 1.13.6 crates (Apache-2.0, in-tree since 1.12.30) expose
`SpeakerEmbeddingManager::{create, add, add_list, remove, search, get_best_matches, verify,
…}` and `OfflineSpeakerDiarization::{process, process_with_callback}`
([docs.rs](https://docs.rs/sherpa-onnx/latest/sherpa_onnx/struct.SpeakerEmbeddingManager.html));
their build script downloads the Windows static or shared archive from the GitHub release
and honours `SHERPA_ONNX_LIB_DIR`
([build.rs](https://docs.rs/crate/sherpa-onnx-sys/latest/source/build.rs)). Features are
`static` and `shared` only — no CUDA or DirectML, which does not matter for a CPU pass.

Between v1.12.15 and v1.13.6 the diarization code gained bounds checks against a SIGSEGV
(1.13.1, #3563), a configurable segmentation window shift (1.13.5, #3769; C API 1.13.6,
#3870) and an offset-by-one fix in frame indexing (#3514). Still open: a heap-use-after-free
in `ComputeEmbeddings()` when an embedding is discarded for NaN on multi-chunk audio
([#3826](https://github.com/k2-fsa/sherpa-onnx/pull/3826)), and a PR for per-segment
confidence ([#3881](https://github.com/k2-fsa/sherpa-onnx/pull/3881)). Source:
[CHANGELOG](https://github.com/k2-fsa/sherpa-onnx/blob/master/CHANGELOG.md).

### 2.2 Segmentation models

Release `speaker-segmentation-models`
([docs](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html)):

| model | files | licence | status |
|---|---|---|---|
| `sherpa-onnx-pyannote-segmentation-3-0` | 5.7 MB fp32, 1.5 MB int8 | MIT ([HF](https://huggingface.co/pyannote/segmentation-3.0)) | documented, the only one in CI |
| `sherpa-onnx-reverb-diarization-v1` | 9.1 MB fp32, 2.3 MB int8 | Rev Model Non-Production License: research, personal or evaluation only, no supply "whether in return for payment or free of charge" ([LICENSE](https://huggingface.co/Revai/reverb-diarization-v1/blob/main/LICENSE)) | documented |
| `sherpa-onnx-reverb-diarization-v2` | 242 MB tarball | same Rev licence ([LICENSE](https://huggingface.co/Revai/reverb-diarization-v2/blob/main/LICENSE)) | release asset only; not in docs, CI or CHANGELOG |

The pyannote model is the powerset model of Plaquet & Bredin 2023: 10 s windows, 7 classes,
at most 3 speakers per chunk and 2 simultaneous
([notes.md](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/pyannote/segmentation/notes.md)).
Nothing newer exists in sherpa-onnx: no pyannote community-1, no Sortformer, no EEND, no
DiariZen. Issue search returns one Sortformer request, open since 2026-04-10 with no
maintainer reply ([#3497](https://github.com/k2-fsa/sherpa-onnx/issues/3497)), and zero
hits for the others.

### 2.3 The clusterer, as implemented

[fast-clustering.cc](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/sherpa-onnx/csrc/fast-clustering.cc):
rows are L2-normalised, the condensed distance is `max(0, 1 − cos)`, and fastcluster is
called with `HCLUST_METHOD_COMPLETE`. With `num_clusters > 0` the tree is cut with
`cutree_k`, otherwise `cutree_cdist(threshold)`; the default threshold is 0.5 and it is a
cosine *distance*
([config](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/sherpa-onnx/csrc/fast-clustering-config.h)).

The embedding stage
([pyannote-impl.h](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/sherpa-onnx/csrc/offline-speaker-diarization-pyannote-impl.h))
produces one embedding per (10 s chunk, local speaker), hop 1 s by default. It does keep
clean frames only — `ExcludeOverlap()` zeroes frames with two active speakers — and skips
any (chunk, speaker) with fewer than 10 clean frames (about 0.17 s) **with no fallback to
whole speech**, where pyannote falls back. There is no `min_cluster_size`.

Contrast pyannote 3.1
([config](https://huggingface.co/befuturepl/diarization/raw/main/config.yaml),
[clustering.py](https://raw.githubusercontent.com/pyannote/pyannote-audio/3.1.1/pyannote/audio/pipelines/clustering.py)):
centroid linkage on L2-normalised vectors, threshold 0.7046 euclidean between centroids
(≈ 0.752 centroid cosine similarity), `min_cluster_size: 12` with small clusters reassigned
to the nearest large centroid, and a whole-speech fallback for chunks with too little clean
speech.

So a 20-minute window yields ~1,190 chunks × up to 3 local speakers of embeddings spanning
0.17–10 s of speech each, and complete linkage lets a cluster exist only if *every* pair
inside it has cosine similarity ≥ 1 − threshold. One poor short embedding permanently blocks
a merge, and nothing absorbs the fragments. With `num_clusters = 2`, `cutree_k` takes the
top split of a diameter-driven tree, which need not align with speakers. That is a
mechanism for both measured failures — 56 clusters with the count free, and 2–29.5%
confusion with the count supplied — and it is inferred from the code, not measured on this
data. The 2025 VBx-in-pyannote paper notes that even centroid AHC yields "hundreds of
clusters" before VBx prunes them
([arXiv 2510.19572](https://arxiv.org/html/2510.19572)).

The C API returns `{start, end, speaker}` only; per-segment embeddings are not exposed, and
the maintainer's answer to the request for them was to patch the implementation or
re-extract from the returned segments
([#1460](https://github.com/k2-fsa/sherpa-onnx/issues/1460)). Any matching against an
enrolled speaker therefore embeds each segment itself.

### 2.4 The embedding manager

[speaker-embedding-manager.h](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/sherpa-onnx/csrc/speaker-embedding-manager.h):
`Add(name, embedding_list)` — "the average of the list is the final embedding" (the
implementation sums and re-normalises); `Search(p, threshold)` returns the best cosine match
if it is ≥ threshold, else an empty string; `Verify(name, p, threshold)`;
`GetBestMatches(p, threshold, n)`. Every stored vector is L2-normalised and scores are plain
dot products. **No score normalisation, no PLDA**, and the same raw cosine threshold applies
whatever the model. The shipped examples use 0.6.

### 2.5 Embedding models

Release `speaker-recongition-models` (the tag is misspelled upstream). English models,
ranked; EER in %, lower is better. AS-norm rows are WeSpeaker's published numbers with
score normalisation that sherpa-onnx does not perform, so the plain-LM rows are the fair
comparison where both exist.

| file | MB | dim | licence | Vox1-O / E / H | source |
|---|---|---|---|---|---|
| `wespeaker_en_voxceleb_resnet293_LM` | 109 | 256 | CC BY 4.0 | 0.447 / 0.657 / 1.183 (+AS-norm) | [README](https://raw.githubusercontent.com/wenet-e2e/wespeaker/master/examples/voxceleb/v2/README.md) |
| `wespeaker_en_voxceleb_resnet221_LM` | 90.6 | 256 | CC BY 4.0 | 0.580 / 0.729 / 1.351 (LM); 0.505 / 0.676 / 1.213 (+AS-norm) | same |
| `wespeaker_en_voxceleb_CAM++_LM` | 27.9 | 512 | CC BY 4.0 | 0.659 / 0.803 / 1.569 (+AS-norm) | same |
| `nemo_en_titanet_large` | 96.7 | 192 | CC-BY-4.0 | 0.66–0.68 / — / — | [HF](https://huggingface.co/nvidia/speakerverification_en_titanet_large), [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_large) |
| `wespeaker_en_voxceleb_resnet34_LM` | 25.3 | 256 | CC BY 4.0 | 0.797 / 0.937 / 1.695 (LM); 0.723 / 0.867 / 1.532 (+AS-norm) | README |
| `3dspeaker_speech_campplus_sv_en_voxceleb_16k` | 28.2 | 512 | Apache-2.0 | 0.73 / 0.89 / 1.76 | [ModelScope](https://www.modelscope.cn/api/v1/models/iic/speech_campplus_sv_en_voxceleb_16k/repo?Revision=master&FilePath=README.md) |
| `3dspeaker_speech_eres2net_sv_en_voxceleb_16k` | 25.3 | 192 | Apache-2.0 | 0.83 / — / — | [ModelScope](https://www.modelscope.cn/api/v1/models/iic/speech_eres2net_sv_en_voxceleb_16k/repo?Revision=master&FilePath=README.md) |
| `wespeaker_en_voxceleb_resnet34` | 25.3 | 256 | CC BY 4.0 | 0.867 / 1.049 / 1.959 | README |
| `nemo_en_titanet_small` | 38.4 | 192 | NeMo toolkit licence (Apache-2.0); CC-BY not established | 1.08 / — / — | [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small) |

The WeSpeaker licence: "the pretrained model … follows the license of its corresponding
dataset. For example, the pretrained model on VoxCeleb follows Creative Commons Attribution
4.0 International License"
([pretrained.md](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md));
VoxCeleb's own licence is CC BY 4.0
([license.txt](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/files/license.txt)). That
closes the "check before shipping" note in the README: attribution required, commercial use
permitted, same terms as TitaNet. The `campplus_sv_en_voxceleb` model this repo dropped for
disagreeing with the others has the weakest Vox1-H of the CAM++ family, which is consistent
with that.

Speed, published: WeSpeaker's ONNX runtime on one Xeon thread with 5 s chunks — CAM++
RTF 0.023, ResNet34 0.061, ECAPA-c512 0.018
([runtime README](https://github.com/wenet-e2e/wespeaker/blob/master/runtime/onnxruntime/README.md)).
For the whole sherpa-onnx pipeline, segmentation dominates: 180 s of audio took 40.7 s
segmentation, 5.4 s embedding, 0.012 s clustering
([#3768](https://github.com/k2-fsa/sherpa-onnx/pull/3768)); doubling the window shift
ratio halved the time at 99.93% frame agreement
([#3769](https://github.com/k2-fsa/sherpa-onnx/pull/3769)). No figure exists for
ResNet293 on CPU; at 4.3× the parameters of ResNet34, expect roughly that ratio.

## 3. Enrollment-conditioned methods

The premise: a clean single-speaker sample already exists, so the system need not discover
who is on the track.

| method | enrollment it needs | measured | runs on CPU / ONNX? | weights |
|---|---|---|---|---|
| TS-VAD ([Medennikov 2020](https://ar5iv.labs.arxiv.org/html/2005.07272)) | one i-vector per speaker, from a first-pass clustering; fixed 4 speakers | CHiME-6 DER 63.4 → 35.8 (dev), 68.2 → 39.8 (eval) | no release | none |
| TS-VAD, ResNet front end ([DKU 2021](https://ar5iv.labs.arxiv.org/html/2102.03649)) | profiles from clustering | DIHARD-III eval 17.03 → 15.43 core | no | none |
| Seq2Seq-TSVAD ([2022](https://arxiv.org/pdf/2210.16127)) | profiles from clustering, up to 30 | VoxConverse 4.55, DIHARD-III 10.77 | no | none |
| NSD-MS2S ([USTC](https://github.com/liyunlongaaa/NSD-MS2S)) | initial RTTM + i-vectors | CHiME-7 macro DER 15.9 | PyTorch training code | no checkpoints |
| S2SND ([Duke, TASLP 2025](https://arxiv.org/html/2411.13849)) | optional enrolled embeddings + a learned pseudo-speaker slot for unknowns | DIHARD-III offline 15.13; CPU RTF 0.21 (16.6M) | reported CPU-feasible; no code found | none |
| Personal VAD ([2019](https://ar5iv.labs.arxiv.org/html/1908.04284)), 2.0 ([2022](https://ar5iv.labs.arxiv.org/html/2204.03793)) | one d-vector | AP 0.932 at 130 K params; 2.0 is 1.0 MB int8 | trivially, if weights existed | Google: none; a GPL-3.0 reimplementation exists ([pirxus](https://github.com/pirxus/personalVAD)) |
| DiCoW ([BUT 2025](https://arxiv.org/html/2501.00114v1)) | per-frame diarization mask, no embedding | AMI-sdm tcpWER 17.6 with true masks; 33.5 with real diarization on NOTSOFAR-1 | HF transformers, 1.0 B params, modified Whisper encoder | CC-BY-4.0 ([HF](https://huggingface.co/BUT-FIT/DiCoW_v3_MLC)) |
| VoiceFilter / -Lite ([Google](https://ar5iv.labs.arxiv.org/html/1810.04826)) | one d-vector | 2-spk WER 55.9 → 23.4; Lite is 2.2 MB | on-device by design | none public; a weaker Apache-2.0 reimplementation |
| OpenSpeakerBeam-SS ([GitHub](https://github.com/helloooideeeeea/OpenSpeakerBeam-SS)) | Resemblyzer embedding | authors call quality "modest" | ONNX Runtime CPU | MIT |
| Verification per segment (sherpa-onnx manager) | averaged embedding of one speaker | the EERs in §2.5 | yes, already linked | see §2.5 |

**What the table says.** Every target-speaker diarizer worth its numbers takes *all*
speakers' profiles as input, and gets them from the clustering pass this repository just
measured as the weak component. None ships ONNX or a CPU inference path. Personal VAD is
exactly the shape wanted — one enrolled voice, a per-frame "is this them" — and Google
released neither code nor weights. DiCoW is interesting for a whisper.cpp user in
principle, but it conditions on a diarization *mask*, so it needs the diarization first,
and its encoder is modified, so it is not a drop-in model file.

S2SND is the one design that formalises partial enrollment: enrolled speakers are pinned,
a learnable pseudo-speaker slot absorbs un-enrolled speech and spawns a new speaker when
its weight exceeds a threshold ([arXiv 2411.13849](https://arxiv.org/html/2411.13849)). No
code was found. The four documented patterns for "some speakers known, others not" are
that slot, PET-TSVAD's pseudo-profiles for speakers a first pass missed
([arXiv 2309.12521](https://arxiv.org/abs/2309.12521)), Kanda's speaker inventory that
tolerates irrelevant or missing profiles
([ar5iv 2006.10930](https://ar5iv.labs.arxiv.org/html/2006.10930)), and the post-hoc
recipe: segment, embed, assign to the nearest enrolled speaker above threshold, else
*Unknown* ([pyannote discussion](https://github.com/pyannote/pyannote-audio/discussions/1667)).
Only the last exists today in ONNX on CPU, and it is what `SpeakerEmbeddingManager` does.

**Designing the gate from the literature.** The spike's open question is the false-accept
rate on a stranger. What is published:

- *Open-set rejection.* Adaptive S-norm gave a 30% relative EER improvement over raw cosine
  and its selected cohorts are 92% same-gender
  ([Matejka 2017](https://www.isca-archive.org/interspeech_2017/matejka17_interspeech.html));
  WeSpeaker's rows above quantify it at 0.867 → 0.787 for ResNet34. Household open-set
  identification with 4 enrollment utterances reports an identification-EER of 6.48% with 2
  enrolled speakers and 14.69% with 7
  ([openFEAT](https://ar5iv.labs.arxiv.org/html/2202.12349)) — the more people enrolled, the
  more a stranger resembles one of them. At a fixed 1% false-accept rate, going from 1 to 5
  enrollment utterances raised detection from 93.35% to 98.04%
  ([VoxBlink2](https://arxiv.org/html/2407.11510)). Practitioner thresholds: 0.5 cosine with
  *Unknown* below it as a pyannote starting point
  ([discussion](https://github.com/pyannote/pyannote-audio/discussions/1667)); 0.75 in a 2026
  streaming pipeline that reached specificity 0.96
  ([arXiv 2608.17972](https://arxiv.org/html/2608.17972v1)).
- *Enrollment length.* Text-independent enrollment overtakes text-dependent only above
  about 3 s; CAM++ EER 8.86% at 3 s vs 2.03% at 10 s
  ([arXiv 2606.16115](https://arxiv.org/html/2606.16115v1)); returns flattened around 57 s in
  the streaming pipeline above. A microphone track supplies minutes, so enrollment length
  is not the constraint.
- *Test-segment length is.* ERes2NetV2 goes 0.61% full-length → 0.98% at 3 s → 1.48% at 2 s;
  ECAPA 1.27 / 1.95 at 3 / 2 s ([arXiv 2406.02167](https://arxiv.org/html/2406.02167v1)).
  WavLM+ECAPA on Vox1-O: 0.88 full → 1.30 at 2 s → 2.36 at 1 s
  ([arXiv 2509.19721](https://arxiv.org/html/2509.19721)). The segment being matched should
  be as long as a turn allows, not a fixed 1.5 s window.
- *Cross-session drift.* ECAPA on VoxCeleb: same session 1.25% EER, a different session the
  same year 1.60%, a one-year gap 2.30%, five years 2.98%
  ([ar5iv 2306.07501](https://ar5iv.labs.arxiv.org/html/2306.07501)). Day-to-day is a
  ~0.3-point step, dwarfed by the segment-length effect. Enrolling once and matching next
  month is supported.

**What it means here.** The spike as planned is the right shape and the only one
available. Three additions from the literature: match on whole turns rather than fixed
windows; measure the false-accept rate as a function of *how many* speakers are enrolled,
not just whether one is; and if a cohort for score normalisation is wanted, the other
tracks of the same session are a natural, licence-free cohort.

## 4. End-to-end neural diarization, and what ships as ONNX

| system | infers count? | max spk | DER | ONNX? | licence | size |
|---|---|---|---|---|---|---|
| EEND-EDA ([Horiguchi](https://ar5iv.labs.arxiv.org/html/2106.10654)) | yes, attractors | trained ≤5 | CALLHOME 14.81 (2-spk 8.07) | none | code only | 6.4 M |
| EEND-VC ([Kinoshita](https://github.com/nttcslab-sp/EEND-vector-clustering)) | via clustering | unbounded | CALLHOME 12.49 | none | code, no weights | — |
| DiaPer ([BUT 2023](https://github.com/BUTSpeechFIT/DiaPer)) | yes, Perceiver attractors | 10–20 | CALLHOME 13.60 | none, but 4.6 M params | MIT, models included | small |
| LS-EEND ONNX ([HF](https://huggingface.co/GradientDescent2718/LS-EEND-ONNX)) | yes, online | 4–10 | CALLHOME 12.11 | community, stateful step models, 44.5 MB | upstream repo has **no licence file** | 8 kHz input |
| Sortformer v1 ([HF](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)) | no, 4 fixed slots | 4 | DIHARD3 ≤4spk 14.76; CH 2-spk 5.85 | community, 514 MB | **CC-BY-NC-4.0** | 123 M |
| Streaming Sortformer v2 ([HF](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)) | no | 4 | DIHARD3 ≤4 13.24; CH 2-spk 6.57 | community ONNX 492 MB; **official GGUF q8 147 MB** | **CC-BY-4.0** | 117 M |
| Streaming Sortformer v2.1 ([HF](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)) | no | 4 | DIHARD3 ≤4 15.09; AMI-IHM 16.67 | community ONNX 492 MB | NVIDIA Open Model License | 117 M |
| pyannote 3.1 (seg-3.0 + AHC) | via clustering | 3 / chunk | DIHARD3 21.4; AMI-IHM 18.8; CH 28.5 | yes, in sherpa-onnx | MIT | 5.7 MB + embedding |
| pyannote community-1 ([HF](https://huggingface.co/pyannote/speaker-diarization-community-1)) | via **VBx** | 3 / chunk | DIHARD3 20.2; AMI-IHM 17.0; CH 26.7 | community: seg 5.9 MB + emb 26.5 MB ([HF](https://huggingface.co/altunenes/speaker-diarization-community-1-onnx/tree/main)); **not in sherpa-onnx** | **CC-BY-4.0** | ~32 MB + PLDA |
| pyannoteAI precision-2 ([changelog](https://www.pyannote.ai/changelog)) | 70% exact on a 2–10 spk internal set | — | DIHARD3 14.7; CH 16.6; AMI-IHM 12.9 | **API only** | proprietary | — |
| DiariZen Large-s80-v2 ([HF](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2)) | via VBx | 4 / window | AMI-SDM 13.9; DIHARD3 14.5 | none | code MIT, **weights CC-BY-NC-4.0** | 278 MB |
| NeMo MSDD ([NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/diar_msdd_telephonic)) | via clustering | 8 | CH 2-spk 3.52 | no | NGC terms | 103 MB |

**Sortformer.** NVIDIA's own export fails on the streaming models (dynamic slicing;
[#15077](https://github.com/NVIDIA-NeMo/NeMo/issues/15077),
[#15536](https://github.com/NVIDIA-NeMo/NeMo/issues/15536)); the working ONNX files are a
community export in a Rust crate that runs them on CPU
([parakeet-rs](https://huggingface.co/altunenes/parakeet-rs/tree/main)), with NVIDIA saying
they do not optimise for CPU but nothing precludes it
([discussion](https://huggingface.co/nvidia/diar_sortformer_4spk-v1/discussions/10)). The
non-ONNX Windows route is NVIDIA's ggml port with a Windows installer and the official
147 MB q8_0 GGUF ([NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp), Apache-2.0).
No CPU real-time factor is published anywhere. Its own paper says sort-loss models "tend to
overestimate the number of speakers in longer recordings"
([arXiv 2409.06656](https://arxiv.org/html/2409.06656v1)); the count is whichever of four
slots clears a post-processing floor. For this recorder that is a 470–490 MB model, a second
runtime, a four-speaker cap and no count inference, in exchange for CALLHOME 2-speaker DER
of 6.6% where the measured pipeline gave 23–49%.

**pyannote community-1** is the realistic upgrade. It keeps segmentation-3.0's quality,
replaces AHC with VBx over a new WeSpeaker embedding plus a PLDA, and is CC-BY-4.0
([HF](https://huggingface.co/pyannote/speaker-diarization-community-1)). The segmentation
exports cleanly; the embedding needed fbank moved outside the graph
([discussion](https://github.com/pyannote/pyannote-audio/discussions/1929)). A full Rust
implementation of the pipeline including VBx exists and matches pyannote at 7.1% vs 7.2% on
VoxConverse dev ([speakrs](https://github.com/avencera/speakrs), Apache-2.0; Windows
support not stated). Which embedding the shipped `plda.npz` matches could not be read (the
files are gated). pyannote 4's VBx itself is a numpy-only GMM variant, Apache-2.0 header
([vbx.py](https://raw.githubusercontent.com/pyannote/pyannote-audio/main/src/pyannote/audio/utils/vbx.py)).

**Count inference.** Nothing open infers 2–4 speakers reliably. precision-2 claims 70%
exact on 2–10 speakers, API only. VBx got the count exactly right in 147 of 216 VoxConverse
files where AHC managed 110 (AHC over-counted 67 files, VBx 12)
([ar5iv 2010.11718](https://ar5iv.labs.arxiv.org/html/2010.11718)). Spectral clustering
with eigengap estimation errs by 0.07–0.35 speakers per recording on AMI but 2.43 on web
video ([Raghav & Sahidullah](https://ar5iv.labs.arxiv.org/html/2403.14286)). A 2026
ONNX-only project using GMM+BIC counting reports 51% exact
([Diarize](https://news.ycombinator.com/item?id=47233487)). DiaPer counts "considerably
more accurately" than EEND-EDA up to 6 speakers, with no exact rate readable
([arXiv 2312.04324](https://arxiv.org/html/2312.04324)); the often-quoted 84.4% for EEND-EDA
on CALLHOME could only be found in secondary snippets. The measured verdict that the count
cannot be inferred is softened to "about 70% of the time, by the best available", which is
not a number to write a label on.

## 5. Clustering alternatives

| method | infers count? | measured vs AHC | needs | numpy-level? | licence |
|---|---|---|---|---|---|
| pyannote 3.1 centroid AHC + `min_cluster_size` 12 | yes | reference: macro DER 19.9 over 8 sets | nothing | yes | MIT |
| VBx ([Landini 2022](https://ar5iv.labs.arxiv.org/html/2012.14952)) | prunes, never adds | CALLHOME SER 8.10 → 4.42; AMI-headset DER 19.61 → 16.33; DIHARD II 21.68 → 18.19; VoxConverse 5.73 → 4.36; in a pyannote-3.1 pipeline 19.9 → 18.1 ([2510.19572](https://arxiv.org/html/2510.19572)) | **PLDA in the embedding's own space** | yes (numpy/scipy) | Apache-2.0 ([repo](https://github.com/BUTSpeechFIT/VBx)) |
| PLDA-scored AHC | yes | Kaldi-era x-vectors: CALLHOME SER 21.13 (cosine) → 8.39 (PLDA); large-margin ECAPA: cosine 1.28 vs PLDA 1.91 EER, PLDA *worse* ([Wang 2022](https://ar5iv.labs.arxiv.org/html/2204.03965)) | PLDA | yes | — |
| NME-SC spectral ([Park 2019](https://ar5iv.labs.arxiv.org/html/2003.02405)) | yes, eigengap | CALLHOME SER 7.29 vs 8.39 PLDA-AHC; CH109 2.63 vs 9.72; RT03 2.21 vs 1.73 (AHC wins) | symmetric eigendecomposition | yes | Apache-2.0 ([SpectralCluster](https://github.com/wq2012/SpectralCluster)) |
| UMAP + HDBSCAN | yes, density | no head-to-head published; senko VoxConverse 13.5 | UMAP | Python | MIT |
| Constrained spectral, must/cannot-link from ASR turns ([Turn-to-Diarize](https://ar5iv.labs.arxiv.org/html/2109.11641)) | yes | CALLHOME DER 10.08 → 5.33 | a constraint source | yes | Apache-2.0 |

**PLDA has evaporated as a scorer and survived as VBx's generative model.** With modern
large-margin embeddings cosine matches or beats PLDA for scoring, and pyannote 3.1, DKU's
VoxSRC system and SpeechBrain's AMI recipe all use cosine. VBx still needs a PLDA trained
in the embedding space, and the BUT repository ships one only for its own ResNet101; the
2025 paper trained one on VoxCeleb2 for WeSpeaker ResNet34-LM, and community-1 ships one
for its own embedding. None exists for TitaNet. VBx's HMM "cannot converge to a higher
number of speakers than the AHC initialisation", so its AHC is deliberately set to
over-cluster and VBx prunes
([run_example.sh](https://raw.githubusercontent.com/BUTSpeechFIT/VBx/master/run_example.sh)).

**Levers with numbers.** Dropping local-speaker embeddings with under 2 s of speech in 8 s
windows moved macro DER 15.9 → 14.3 and mean speaker-count error 0.58 → 0.16 — "very short
segments often contain overlapped speech and provide poor speaker representation"
([2510.19572, Table 1](https://arxiv.org/html/2510.19572)). An absolute `min_cluster_size`
breaks when embedding density changes (13 speakers collapsed to 2 at a different stride); a
relative one restored it ([arXiv 2606.08505](https://arxiv.org/html/2606.08505)). The
one-to-one constraint that two local speakers in the same chunk cannot share a cluster is
worth 0.4 macro-DER points. No published head-to-head exists for linkage type or embedding
window length; practice is average linkage on 1.5 s / 0.25 s (BUT), 1.28 / 0.32 s (DKU),
3 / 1.5 s (SpeechBrain), centroid by hyperparameter search (pyannote), and complete linkage
in sherpa-onnx alone.

**Rust.** [kodama](https://docs.rs/kodama/latest/kodama/) 0.3 (MIT) provides
single/complete/average/ward/centroid/median linkage on a condensed matrix with no flat-cut
helper; [linfa-hierarchical](https://lib.rs/crates/linfa-hierarchical) 0.8 wraps it with
`Criterion::{NumClusters, Distance}`. Symmetric eigendecomposition for spectral clustering:
[nalgebra](https://lib.rs/crates/nalgebra) (Apache-2.0) or [faer](https://lib.rs/crates/faer)
(MIT). No VBx, NME-SC or UMAP crate was found. Since sherpa-onnx does not expose the
per-segment embeddings, a replacement clusterer means running the extractor from the app,
which is the same work the recognition spike needs anyway.

**What it means here.** If clustering is ever re-measured, it should be re-measured with
centroid linkage, a relative minimum cluster size, a 2 s minimum on embedded speech and the
one-to-one constraint — pyannote 3.1's recipe, reimplementable in a few hundred lines of Rust
on kodama — before any conclusion about the embeddings is drawn from it. That is a
different experiment from the one that was run, and the verdict's *other* objection (no
signal of good versus bad in the output) is untouched by it, though VBx does produce
per-frame posteriors that could carry one.

## 6. Transcript text for attribution

| method | trained or zero-shot | model | before → after | local? |
|---|---|---|---|---|
| DiarizationLM ([Wang 2024](https://arxiv.org/html/2401.03506v4)) | fine-tuned LoRA | PaLM 2-S | WDER 5.32 → 2.37 Fisher; 7.72 → 4.25 Callhome | no |
| DiarizationLM released ([HF](https://huggingface.co/google/DiarizationLM-8b-Fisher-v2)) | fine-tuned | Llama-3-8B, Llama 3 licence; GGUF Q4_K_M 4.92 GB ([HF](https://huggingface.co/mradermacher/DiarizationLM-8b-Fisher-v2-GGUF)) | WDER 5.32 → 3.28 Fisher; 7.72 → 6.66 Callhome | yes, llama.cpp |
| DiarizationLM, no fine-tune | zero / one-shot | PaLM 2-S / 2-L | WDER 5.32 → **11.96** / 5.94 | — |
| Lexical SEC ([Paturi 2023](https://arxiv.org/html/2306.09313)) | fine-tuned | RoBERTa-base, 125 M | WDER 2.30 → 1.73 Fisher; 4.23 → 3.28 RT03 | yes, CPU |
| AG-LSEC ([2024](https://arxiv.org/html/2406.17266v1)) | fine-tuned, acoustic + lexical | RoBERTa-base + encoder | WDER 2.37 → 1.58 Fisher | yes, CPU |
| WillisDiarize ([Efstathiadis 2024](https://arxiv.org/html/2406.04927v3)) | fine-tuned QLoRA | Mistral-7B, non-commercial | deltaCP −46 / −54 / −24% by ASR; **zero-shot +1677 / +782 / +377%** | yes, 7 B |
| Identity-aware refinement ([2025](https://arxiv.org/html/2509.15082v1)) | training-free, **gated by acoustic confidence** | GPT-4.1 / Qwen3-8B (Apache-2.0) | DER 23.05 → 16.19 / 17.72 on the paper's own set; Qwen fails on AMI (23.12 vs GPT 18.42) | yes (Qwen) |
| Sound of Healthcare ([2024](https://arxiv.org/html/2402.07658)) | zero-shot and CoT | GPT-4, Gemini, Claude 2 | D-WER 12.14 (Whisper) → 30.5–35.1 zero-shot; 10.77 with chain-of-thought | no |
| SpeakerLM text baselines ([2025](https://arxiv.org/html/2508.06372v2)) | both | Qwen2.5-7B | cpCER 23.20 → **51.01** zero-shot; → 22.65 fine-tuned | yes |
| Text-only speaker change ([2025](https://arxiv.org/html/2506.11344)) | fine-tuned | T5-3B | WDER 4.9 vs audio 20.6 on ≤15 min recordings; 11.4 vs 8.0 on longer | yes, 3 B |
| Speaker naming, MediaSum ([2024](https://arxiv.org/html/2407.12094)) | fine-tuned | RoBERTa-large | P 80.3 / R 50.0 / F1 61.6; recall ceiling 67% because names are never said | yes |

**Three findings, consistently.** First, plain prompting on raw diarized text makes things
worse in every direct test, across model sizes and vendors; the failure mode is the LLM
rewriting content despite instructions. Second, the gains that exist come from either
fine-tuning on paired (wrong, right) transcripts — which needs a corpus this project does
not have — or from gating the LLM to segments the acoustic pass is unsure about. Third,
the open DiarizationLM checkpoint keeps 38% of the Fisher gain and 14% on Callhome, and is
trained and evaluated on two-speaker English telephone speech only; nobody has published
what it does elsewhere. Text-only speaker change detection beating audio on short recordings
is real but the systems are two-speaker, English, and lose on recordings over 15 minutes.

**Naming.** From text alone, a recall ceiling of about two thirds because most speakers are
never named; unmatched speakers map to null. A commercial "speaker identification" feature
requires names or roles to be supplied up front
([AssemblyAI](https://www.assemblyai.com/blog/assemblyai-speaker-identification-diarization)).

**Word boundaries.** Whisper's native word timing is weak (word-segmentation recall 52%
on AMI, 60% after forced alignment; [WhisperX](https://arxiv.org/pdf/2303.00747)), and a
single badly swapped output scored 15.1% DER but 30.7% cpWER
([AssemblyAI](https://www.assemblyai.com/blog/whisper-speaker-diarization)) — the
segment-level and word-level metrics diverge exactly at turn boundaries. No paper measures
segment-level against word-level assignment on the same audio.

**What it means here.** Text is a correction layer over an acoustic labelling, never a
source of labels, and the correction is worth having only if trained or gated. For this
recorder the transcript's most credible use is the cheapest one: ASR-detected turn
boundaries as must/cannot-link constraints on an acoustic pass, which cut CALLHOME DER by
46% relative ([Turn-to-Diarize](https://ar5iv.labs.arxiv.org/html/2109.11641)) — but that
constrains clustering, which is declined. Under the recognition route, the natural use is
narrower still: when a matched speaker addresses someone by name, that is evidence for the
*other* party, and the literature says to treat it as a hint with about 60% precision, not
a label.

## 7. Cues generic diarizers ignore

| cue | evidence it helps | CPU-cheap? |
|---|---|---|
| Prosodic / long-term features (F0, energy, formants, HNR, LTAS) | ~30% relative DER vs the best RT-07 system, GMM era ([Friedland 2009](https://api.openalex.org/works/doi:10.1109/TASL.2009.2015089?select=title,publication_year,abstract_inverted_index)); AMI far-field i-vector 15.01 → 13.37 with jitter/shimmer/prosody ([Zewoudie 2016](https://www.isca-archive.org/odyssey_2016/zewoudie16_odyssey.pdf)); **no 2020+ fusion with x-vectors/ECAPA found** | yes |
| Idiolect (word n-grams) | speaker-verification EER 9% alone, 16% at 50% WER, needing 8 sessions' worth of text ([Campbell 2003](https://www.isca-archive.org/eurospeech_2003/campbell03b_eurospeech.pdf)); per-utterance authorship on Fisher AUC 0.71 ([2025](https://arxiv.org/html/2507.08660)) | yes |
| Turn-taking structure | turn structure alone shifts AHC DER by up to 4.99 points between sets; voices ≤ 0.53 ([Seyfarth 2021](https://arxiv.org/pdf/2106.05792)); ASR turn constraints CALLHOME 7.76 → 5.33 ([Turn-to-Diarize](https://arxiv.org/pdf/2109.11641v2)); no TurnGPT/VAP prior in any diarizer | yes |
| Device / channel fingerprint | 14 phones at 96.4% from MFCC-SVM; **non-speech frames alone 98.4%, EER 0.47%**, collapsing under additive noise ([Hanilçi & Kinnunen 2014](https://cs.uef.fi/sipu/pub/DSP2014.pdf)); blind channel response to Itakura ≤ 0.5 at SNR ≥ 10 dB ([Gaubitch 2013](https://api.openalex.org/works/doi:10.1109/TASL.2013.2270406?select=title,publication_year,abstract_inverted_index)) | yes |
| Codec / bandwidth | 7 VoIP codecs identified from 4 s of decoded PCM ([Jenner & Kwasinski 2012](https://ieeexplore.ieee.org/document/6288234/)); a codec CNN turned out to key on the **cutoff frequency** ([2024](https://arxiv.org/html/2407.21545v1)); Opus signals 4/6/8/12/20 kHz bandwidth per packet ([RFC 6716](https://www.rfc-editor.org/rfc/rfc6716)); **no diarization use found** | yes |
| Reverberation / distance, single channel | non-intrusive DRR + MFCC: −34% speaker error on *simulated* multi-speaker rooms, −56%/−46% in reverberant rooms, +9% DER in a dry room, gains concentrated on same-gender pairs ([Hu 2015](https://uol.de/f/6/dept/mediphysik/ag/sigproc/download/papers/SP2015_46.pdf)); blind RT60 ρ 0.836 on ACE ([Gamper & Tashev](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/09/Blind_reverberation_time_estimation_Gamper_IWAENC_2018.pdf)); no real-room result | yes |
| Semantic constraints (BERT turn-change detection into spectral clustering) | cpWER 41.67 → 31.11 and 17.31 → 14.95 on two Mandarin multi-speaker corpora ([2023](https://arxiv.org/pdf/2305.12927), [2025](https://arxiv.org/html/2408.12102)); only 9.37 → 9.12 DER on a proprietary multi-speaker set | moderate |

**Where the mix happens.** Whether per-source artefacts reach a loopback tap depends on
where the remote sources are mixed. Some real-time voice applications send each remote
source as its own Opus stream and decode and mix on the receiving client (documented by
two widely used ones; inferred for a third from an SDK that exposes per-source raw audio
beside the mix). Others mix on a server and send one re-encoded stream. On a client-side
mix, each remote source's Opus bandwidth mode, DTX and comfort-noise behaviour and residual
noise floor arrive at the tap unaltered; on a server mix the re-encode erases codec
framing, but a mix is linear, so upstream microphone response, room and noise-suppressor
residue still ride on each speaker's segments.

Every one of those is measurable cheaply — a spectral rolloff, a noise-floor spectrum in
the gaps of each speaker's turns, a blind channel estimate — and the device-identification
literature says the noise floor is the *most* informative part. No diarization paper uses
any of it. The only adjacent work trains embeddings to exploit rather than suppress
acoustic conditions, with no public numbers
([IBM 2020](https://research.ibm.com/publications/speaker-embeddings-incorporating-acoustic-conditions-for-diarization)).
Two cautions: generic embeddings already absorb channel information — probing shows they
encode "channel and content information in addition to speaker identity"
([arXiv 2212.07068](https://arxiv.org/abs/2212.07068)) — which is part of why telephone
two-speaker DER is low; and the device-fingerprint numbers collapse under additive noise.
Whether a per-speaker channel signature separates two same-sex remote speakers better than
their voices do is an open, cheap experiment on exactly the track type this recorder
captures, and every corpus measurement so far removed that signal on purpose by summing
clean channels.

**Prosody** was a real gain in the GMM era and nobody has re-tested it against deep
embeddings; probing suggests ECAPA-style pooling discards dynamic prosody
([arXiv 2501.05310](https://arxiv.org/abs/2501.05310)), so it is formally complementary,
and also intra-speaker variable. **Idiolect** needs many sessions of text, not seconds.
**Turn-taking** is the strongest of the ignored cues on the evidence: on Fisher, how the
turns are structured moved AHC error ten times more than whose voices were in it.

## 8. Same-sex pairs

**Verification evidence.** VoxCeleb1-H is, by construction, 552,536 trials where both
sides share nationality and gender ([VoxCeleb2](https://ar5iv.labs.arxiv.org/html/1806.05622)).
Every published system pays 2.1–2.7× on it relative to Vox1-O, and the ratio does not shrink
with model strength:

| model | Vox1-O | Vox1-H | H/O | in sherpa-onnx? |
|---|---|---|---|---|
| ECAPA-TDNN C=1024 ([2020](https://ar5iv.labs.arxiv.org/html/2005.07143)) | 0.87 | 2.12 | 2.44 | no |
| WeSpeaker ResNet34-LM (+AS-norm) | 0.723 | 1.532 | 2.12 | yes |
| WeSpeaker CAM++ (+LM, AS-norm) | 0.659 | 1.569 | 2.38 | yes |
| 3D-Speaker CAM++ en | 0.73 | 1.76 | 2.41 | yes |
| 3D-Speaker ERes2NetV2 ([2024](https://arxiv.org/html/2406.02167v1)) | 0.61 | 1.45 | 2.38 | zh only |
| WeSpeaker ResNet293-LM (+AS-norm) | 0.447 | 1.183 | 2.65 | yes |
| ReDimNet-B6 ([MIT](https://github.com/IDRnD/ReDimNet/blob/main/EVALUATION.md)) | 0.40 | 1.05 | 2.63 | no |
| WavLM-Large + ECAPA ([Microsoft](https://github.com/microsoft/UniSpeech/blob/main/downstreams/speaker_verification/README.md)) | 0.431 | 1.154 | 2.68 | no |
| TitaNet-L | 0.66–0.68 | **not reported** | — | yes |

Gender-conditioned figures exist mostly as fairness audits: in the 2013 mobile NIST SRE
"all submissions performed worse for females … on average 49.35% greater"
([Hutiri & Ding 2022](https://ar5iv.labs.arxiv.org/html/2201.09486)); Fair-Gate on Vox1-H
reports female false-match 4.49% vs male 3.80%
([arXiv 2603.11360](https://arxiv.org/html/2603.11360)); the direction flips under
reweighting ([arXiv 2207.07776](https://arxiv.org/abs/2207.07776)) and VoxCeleb2 is 61% male.
No official NIST per-gender table could be retrieved.

**Diarization evidence** is essentially one paper. Amazon's factorial remix of Fisher
([Seyfarth et al. 2021](https://ar5iv.labs.arxiv.org/html/2106.05792)): AHC on 1.5 s
subsegments gave **FF 3.49 / MM 3.02 / mixed 2.83 DER**, all pairwise significant; at 0.75 s
subsegments FF 3.83 / MM 4.17 / mixed 2.73 — shortening the window hurt same-gender pairs
only; with Bayesian-HMM resegmentation FF 2.79 / MM 2.40 / mixed 2.57 — **the penalty
disappeared**. Qualitative corroboration: a DIHARD-III system paper says same-gender mixes
are "often very poor" without numbers
([arXiv 2107.02357](https://ar5iv.labs.arxiv.org/html/2107.02357)), and a pyannote issue
about similar-pitch speakers was closed *wontfix*
([#1712](https://github.com/pyannote/pyannote-audio/issues/1712)). TitaNet publishes no
Vox1-H figure at all, so the model this repository measured with has no documented
same-gender number.

**Why.** Nine interpretable acoustic parameters — median F0, pitch range, spectral slope,
vocal-tract length among them — predict embeddings as well as seven principal components
and "some principal dimensions operate differently for male and female speakers"
([Huckvale 2025](https://arxiv.org/abs/2510.16489)); removing the between-gender axis
removes the largest discriminative direction. Short segments amplify it: ResNet34 Vox1-H
≈1.9 full → 2.68 at 3 s → 3.78 at 2 s; ERes2NetV2 1.45 → 2.06 → 2.98
([arXiv 2406.02167](https://arxiv.org/html/2406.02167v1)).

**What fixes it, with same-gender numbers where they exist.**

| fix | measured | same-gender-specific? | cost |
|---|---|---|---|
| longer windows / speaker-level averaging | 1.5 → 0.75 s raised FF/MM DER, not mixed (Amazon); Vox1-H 2.98 → 1.45 from 2 s to full length; identical twins EER 0.20 → 0.10 from 5 s to 30 s ([2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10885345/)) | **yes** | coarser boundaries |
| HMM / VBx resegmentation | FF 3.49 → 2.79, MM 3.02 → 2.40 (Amazon); CALLHOME 8.10 → 4.42 (VBx) | **yes** | PLDA + a VB pass |
| stronger embedding | ResNet34-LM → ResNet293-LM, Vox1-H 1.532 → 1.183 (−23%) | Vox1-H is same-gender by construction | 25 → 109 MB, ~4× CPU |
| AS-norm | ResNet34 Vox1-H 1.959 → 1.606 with QMF; ECAPA512 2.310 → 2.105 | Vox1-H | a cohort |
| SSL front end | WavLM+ECAPA Vox1-H 1.154 vs fbank ECAPA 2.127 (−46%) | Vox1-H | 63–316 M params; DiariZen weights non-commercial |
| enrollment / target-speaker | sidesteps clustering entirely | not measured by gender | needs enrolled voices |

**What it means here.** The finding on Btr001 is real and generalises in direction: the
same-sex pair is harder, in every model, by a factor of about 2.5 on verification error.
But 2.5 × (1–3%) is not 29.5%. The two documented fixes with same-gender-specific numbers —
longer embedding spans and HMM resegmentation — are both things the recognition route gets
for free (a whole turn, or a whole microphone track, is the embedding span) and both are
things the measured clusterer lacked. The cheapest model upgrade that is documented to help
this case is ResNet293-LM at 109 MB, CC BY 4.0; the cheap one at the same size as ResNet34,
WeSpeaker CAM++-LM, is documented only marginally better on Vox1-H and about 2.6× faster.

## 9. What runs locally via ONNX on CPU

Everything above, reduced to what could actually ship from this repository.

| component | ships as ONNX today | licence | size | note |
|---|---|---|---|---|
| pyannote segmentation-3.0 | yes, sherpa-onnx | MIT | 5.7 MB | in use |
| WeSpeaker ResNet34-LM | yes, sherpa-onnx | CC BY 4.0 | 25.3 MB | licence now established |
| WeSpeaker CAM++-LM | yes, sherpa-onnx | CC BY 4.0 | 27.9 MB | 2.6× faster than ResNet34 on CPU |
| WeSpeaker ResNet293-LM | yes, sherpa-onnx | CC BY 4.0 | 109 MB | best Vox1-H shipped |
| NeMo TitaNet-large | yes, sherpa-onnx | CC-BY-4.0 | 96.7 MB | no Vox1-H published |
| 3D-Speaker CAM++ / ERes2Net en | yes, sherpa-onnx | Apache-2.0 | 28.2 / 25.3 MB | weaker on Vox1-H |
| `SpeakerEmbeddingManager` | yes, sherpa-onnx C API | Apache-2.0 | — | cosine ≥ threshold, averaged enrollment |
| pyannote community-1 seg + emb | community export | CC-BY-4.0 | 5.9 + 26.5 MB | needs VBx + PLDA; not in sherpa-onnx; Rust pipeline exists |
| VBx | numpy reference; no Rust | Apache-2.0 | — | needs a PLDA matching the embedding |
| Streaming Sortformer v2 | community ONNX; official GGUF via ggml | CC-BY-4.0 | 492 MB / 147 MB | ≤4 speakers, no count inference, no CPU RTF published |
| Sortformer v1 | community ONNX | **CC-BY-NC-4.0** | 514 MB | not shippable |
| DiariZen | none | weights **CC-BY-NC-4.0** | 278 MB | not shippable |
| reverb diarization v1 / v2 | yes, sherpa-onnx | **non-production only** | 9.1 MB / 242 MB | not shippable |
| LS-EEND | community ONNX | **no licence file** | 44.5 MB | 8 kHz; not shippable |
| DiaPer | none (4.6 M params, exportable) | MIT | small | count-inferring EEND; would need an export |
| DiarizationLM-8B | GGUF (llama.cpp, not ONNX) | Llama 3 | 4.9 GB | 2-speaker telephone English |
| RoBERTa-base lexical corrector | trainable, exportable | — | 125 M | needs a paired corpus |
| Personal VAD, VoiceFilter-Lite, TS-VAD, S2SND | **no public weights** | — | — | — |

## 10. What this changes for the spike, and what it does not

**Unchanged.** Clustering stays declined; the count stays uninferable by anything available
(≈70% exact at best); no end-to-end model is worth a second runtime for a four-speaker cap
and no count; text cannot originate a label; and the spike's gate — the un-enrolled speaker
— is exactly the question the open-set literature says decides such systems.

**Changed.**

1. *The cause of the measured failure is narrower than "clustering".* It is complete
   linkage, no minimum cluster size, no fallback, on 0.17–10 s embeddings. If anyone ever
   re-measures clustering, it must be with pyannote 3.1's recipe or VBx, not with the
   sherpa-onnx default, or the result says nothing about clustering in general. The
   verdict's other objection — nothing in the output separates a good day from a bad one —
   is not answered by that, but VBx posteriors and the pending per-segment confidence in
   sherpa-onnx are the places such a signal would come from.
2. *The same-sex finding generalises, but is small.* Embed whole turns, never fixed windows,
   and prefer ResNet293-LM or at least CAM++-LM over ResNet34-LM for the matching pass; the
   Vox1-H column is the number to watch, and TitaNet has none.
3. *The gate has a design from the literature.* Match iff cosine ≥ threshold on a whole
   turn; measure false accepts against deliberately un-enrolled speakers **as a function of
   how many speakers are enrolled** (open-set error roughly doubles from 2 to 7 enrolled);
   sweep the threshold 0.4–0.85 as planned; and if score normalisation is wanted, the other
   tracks in the session are a cohort. The enrolled sample should be at least 10 s and
   there is nothing to gain past about a minute; a sample from another day costs about a
   third of a point of EER.
4. *The runtime should move.* `sherpa-rs-sys` is archived; the official `sherpa-onnx`
   crate carries the same C API, the SIGSEGV bounds checks the pinned version lacks, and
   the configurable window shift. This is a build change for the tone pass too, and is not
   part of the spike.
5. *There is one new experiment worth its cost.* Per-speaker channel signature on a real
   output-endpoint track — spectral rolloff and the noise floor between words — measured
   for whether it separates two remote speakers the voices confuse. Nobody has published it,
   it costs an afternoon of signal processing, and it is the one cue this recorder's track
   type carries that the corpora used so far were built to remove. It should be measured on
   a corpus-style construction first (mix two clean channels through two different Opus
   bandwidth modes), then sanity-checked on a real track, in that order.

## 11. Verified and inferred

Verified against the primary page: every licence, size, EER and DER above that carries a
link; the sherpa-onnx linkage, thresholds, window, hop, clean-frame logic and 10-frame skip
(read from source); the manager's comparison semantics; the pinned binding version and its
archival; the WeSpeaker licence statement; the CHANGELOG entries and issue states.

From search snippets only, not confirmed against the paper: EEND-EDA's 84.4% exact-count
figure; Jenner & Kwasinski's per-codec error rates; the "three loudest streams" claim for
one of the client-side mixers.

Inferred, not measured: the mechanism connecting complete linkage to the 56-cluster result
(consistent with the code and with the 2025 paper, not run on this data); that the third
application mixes client-side (from its per-source SDK callbacks); that a linear server mix preserves upstream
channel signatures; the ResNet293 CPU cost from its parameter count; that pyannote
community-1's shipped PLDA matches its own embedding (files are gated).

Not found, after looking: any ONNX or CPU release of TS-VAD, S2SND, Personal VAD or
VoiceFilter-Lite; any official Sortformer ONNX; any Sortformer, EEND or community-1 support
in sherpa-onnx as of v1.13.6; a Vox1-H figure for TitaNet; a same-gender diarization
breakdown other than the Amazon paper; any 2020+ fusion of prosody with deep embeddings;
any use of codec, bandwidth, DTX or noise-floor cues in a diarizer; any head-to-head of
linkage types or embedding window lengths; any measurement of DiarizationLM outside
two-speaker telephone English.
