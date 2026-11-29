UPDATE 2 (2026-11-29, host-verified): all core facts now verified against the live
benchmark build code on czc26 and written into main.tex/main_if.tex as a per-family
table (tab:preproc). Key corrections vs the first manuscript draft: (1) the
filtering/ICA chain applies to Shin MA/MI ONLY — TU-Berlin cognitive tasks and
ds007554 are epoched WITHOUT filtering; (2) fnirs scaling is x1e3 for datasetB
only, x1e6 for everything else including ds007554 (code default, no config
overrides); (3) session labels have three provenances — recorded (ds007554 x3,
HEFMI x2), ISI-gap-inferred >30s (n-back/DSR), positional contiguous blocks
(legacy datasetA/WG — coincides with real sessions for MA/MI, unverifiable for
WG); (4) HEFMI upstream clinical preprocessing is not recoverable (builder was
on amax, host dead) — disclosed rather than guessed. Validation splitting
verified: trial-grouped within training sessions, NOT session-isolated — the
manuscript already disclosed this correctly.
(stanet_work/third_party/STA-Net/preprocessing/) and written into main.tex and
main_if.tex. Session-inference for datasetB disclosed as contiguous-block
session-equivalents. REMAINING UNVERIFIED: ds007554 native-rate resampling method
(250/256Hz), HEFMI 90-channel montage handling and 11Hz fNIRS treatment, motion
correction on clinical recordings. The harness mirror is missing src/data/splits.py
— sync it from a host when connectivity returns to close these slots.

Reviewer M9 asks the main text to disclose: filtering / motion correction / MBLL /
baseline handling, HEFMI 90-channel treatment, 250/256→200Hz resampling, HEFMI
11Hz vs 10Hz, and the session-inference method for datasetA/WG with validation.

The frozen ledger records carry training/eval metadata only (no preprocessing
parameters), and the preprocessing pipeline source lives on the execution hosts.
The facts below must be confirmed against `src/data/` on amax-lx/czc26 before
they enter the manuscript. Items marked [CONFIRM] are placeholders that MUST NOT
survive into the paper unverified.

## Already in the manuscript (verified, keep)

- EEG windows: 600 samples at 200Hz = 3s; stride 200 samples (400-sample overlap);
  ten windows per trial.
- fNIRS: eleven 30-sample lag windows per EEG window.
- Amplitude scaling is a fixed unit conversion, not a fitted statistic;
  channel-coordinate interpolation uses fixed coordinates.
- No preprocessing stage fits partition statistics (no train/test leakage through
  normalization) — IF this is true; verify there is no per-channel z-scoring
  fitted on data before confirming. [CONFIRM against src/data/]

## Slots to fill from the harness source

### EEG chain [CONFIRM each]
- bandpass band: ____ Hz (e.g. 0.5–50?)
- notch filter: yes/no, frequency ____
- resampling: datasetA/B native ____ Hz → 200Hz method (FFT? polyphase?);
  ds007554 native 250/256Hz → 200Hz method ____
- HEFMI native EEG rate ____ Hz
- channel selection/interpolation for differing montages: fixed coordinate map —
  document the coordinate source file

### fNIRS chain [CONFIRM each]
- native sampling: Shin datasets 10Hz? HEFMI 11Hz? — the reviewer explicitly
  contrasts "HEFMI 11Hz vs 10Hz", so the paper must state both native rates and
  the handling
- optical density conversion: MBLL yes/no; DPF value ____; path length ____
- motion correction: none / spline / wavelet / tPCA — which?
- bandpass for HbO/HbR: ____ Hz
- baseline: zero-mean per window? per trial? none?
- resampling/alignment to EEG window grid: the eleven 30-sample lag windows —
  at what effective rate?

### HEFMI 90-channel handling [CONFIRM]
- 90 channels = EEG+fNIRS combined montage? How many EEG vs fNIRS optodes?
- interpolation onto the fixed coordinate grid: method and coordinate source

### Session inference (datasetA/WG) [CONFIRM — reviewer names this directly]
- the paper's P2 protocol is session-held-out, but for datasetA/WG session labels
  are described as "inferred". State: inference method (acquisition timestamps?
  file ordering? marker discontinuities?), per-subject session counts before/after
  inference, and validation (e.g. agreement with dataset documentation / marker
  structure). If any subject's sessions are ambiguous, say how they were handled.

## Once confirmed

Insert the consolidated paragraph into `main.tex` / `main_if.tex` extending the
existing `\paragraph{Windowing and preprocessing.}` block, and mirror a compressed
version into `main_icme.tex` if space allows. Do not submit with any [CONFIRM]
slot unresolved — a wrong preprocessing claim in a reproduction-audit paper is
worse than an absent one.
