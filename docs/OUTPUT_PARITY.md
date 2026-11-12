# MinerU output compatibility

The compatibility target is the native pipeline in
`mineru`, commit `6d60c171`, on Bianbu riscv64.
Markdown comparisons use the same original PDF bytes, model files, selected
pages, language, parse method and enabled features. Equality means identical
UTF-8 bytes, including whitespace, formula markup, table HTML and image
references. The native implementation does not invoke MinerU or Python.

## Reproducible runtime

The board oracle uses ONNX Runtime `1.24.2+spacemit.a1`, NumPy `2.3.5`,
Pillow `12.3.0`, OpenCV Python `5.0.0`, pdftext `0.7.1`, pypdfium2 `5.10.1`
and tokenizers `0.23.2`. The C++ build uses OpenCV `4.10.0`. Private resize
implementations reproduce the oracle's Pillow filters and scalar/RVV OpenCV
linear interpolation where the installed C++ library differs.

For CPU comparisons, request 144 dpi and four inference threads. RT-DETR table
detectors use an independent pool of six threads, matching MinerU's default;
`MINERU_RTDETR_THREADS` overrides that pool. This matters for quantized model
outputs even when input tensors are identical. Set
`FILE2MD_PDFIUM_LIBRARY` to the same `libpdfium.so` as the oracle, or install
that runtime in the existing File2MD third-party cache. Different PDF
renderers can change model inputs and image-reference hashes.

Both `cpu` and `k3-int8` presets use the reference's 64-page processing
window. Window size is part of the inference configuration: OCR recognition
packs crops across all pages in that window, so changing it changes padding
and can change quantized outputs. In the 12-page zh-15 document, the old
8-page CPU window recognized 461 table crops separately from the final 75;
the reference recognized all 536 together. The crops themselves were byte
identical, but two spaces and a cell-refinement confidence gate differed.
Independent replay of all 536 crops matched every quad, pixel, input tensor,
recognized text and confidence exactly. The frozen public struct initializer
remains 8; callers constructing a config directly must select 64 explicitly
for this reference, and match any Python `MINERU_PROCESSING_WINDOW_SIZE`
override. A larger window also retains more page images in memory.

The public service header, pybind extension interface, Python facade, SDK
targets and packaging entry points remain unchanged. See
[SDK_COMPATIBILITY.md](SDK_COMPATIBILITY.md) for the integration boundaries.

## Implemented alignment

The native stages align PDF rendering and character extraction, layout input
and box rounding, OCR crop geometry and batch ordering, CTC blank confidence,
formula preprocessing and decoding, table detection/refinement and cross-page
merging, paragraph assembly and Markdown rendering. OCR recognition keeps its
input images immutable: color conversion allocates independent storage rather
than modifying a page through a shallow ROI alias.

Paragraph language detection uses the same prediction-only fastText 0.9.2.4
sources and unmodified `lid.176.ftz` bytes as the Python oracle, embedded at
build time. Character-ratio approximations do not reproduce mixed Chinese and
English reference paragraphs. The wrapper reproduces newline/surrogate removal
and the oracle's Japanese-to-Chinese mapping. Paragraph merging also retains
the original line bounds before any column or page continuation is appended.

Regression fixtures are generated from the Python reference functions and
stored under `tests/fixtures`. They cover preprocessing tensor hashes,
postprocessing, OCR geometry and 62 formula-splitting cases, and 38 table-merge
cases, plus 18 independent cross-page footnote-order cases. Transferred
footnotes receive the retained table body's reading order plus their offset;
keeping the next page's local order would place notes before a preceding
caption or body when rendering. The fixtures cover two/three pages, multiple
notes and different body orders. Model-backed end-to-end checks run separately
on the board.
Native text tests additionally cover 93 Python character-reconstruction cases,
90 real paragraph language predictions and a three-block column/page merge.
Formula-number rendering also covers 104 cases generated from the actual
Python normalization function, including full-width characters, unmatched
parentheses and Unicode whitespace. The tag follows the formula immediately,
without an inserted space.

Inline equations are wrapped in math delimiters before span whitespace is
stripped, matching Python's renderer. Leading/trailing whitespace in the LaTeX
therefore remains inside `$...$`. A real zh-12 formula exposed a one-byte
trailing-space difference; six native cases also cover tabs, newlines,
non-breaking spaces and a whitespace-only equation.

The formula-number optimizer also matches 363 actual Python sequence results
for adjacent equations, number labels and ordinary text. Matching uses the
original neighbors in reading order, after visual-block grouping.

Post-OCR rotates crops with height/width >= 1.5 before recognition and accepts
scores strictly greater than 0.5. The original zh-07 crop at PDF bbox
[271,496,274,501] demonstrates why this matters: without rotation it becomes
"0" at score 0.766; Python rotates it and rejects "o" at score 0.479.

Inline table formulas retain their original pixel geometry and layout score,
and use escaped <eq> tokens. Their areas are masked before table OCR detection,
detected boxes are split at formula masks, and recognition reads the original
unmasked image. Rotated tables follow the reference inline-object gate.
Preserving formula confidence is essential: the 19 formula tokens in zh-07's
two tables have scores 0.45--0.65, triggering Python's per-cell OCR refinement.
Assigning confidence 1.0 incorrectly bypassed that refinement.

The Python environment uses OpenCV 5.0 while the native board library is 4.10.
OCR uses a private copy of the reference minimum-area rectangle calculation
and direct corner construction, retaining the original upstream license.
The angle convention and float intermediates matter at half-pixel boundaries:
zh-07's final differing cell changed a DB corner from y=10 to y=11 and then
recognized `0.53***` instead of `0.53**`. Regression checks include 258 actual
Python rectangle cases and this observed contour, including integer rounding.

Perspective crops also follow OpenCV 5's unquantized floating-point bicubic
interpolation. OpenCV 4's lookup table changes pixel values even with identical
quads. The private interpolation keeps the reference's fused multiply-add
operations explicit, so compiler contraction defaults cannot change them.
All 41 board-Python crop fixtures match on x86 and RISC-V, including tilted,
vertical, out-of-bounds, and wide crops, plus the actual zh-07 table cell.
The native implementation is adapted from genericWarp and bicubicRef and
retains OpenCV attribution and the Apache 2.0 license.

DB coordinates preserve NumPy's mixed precision when scaling back to a page:
the float32 box is divided by the map extent before the float64 shape metadata
promotes multiplication by the source extent. Rounding both operations as
float32 changes half-pixel boundaries. The real en-10 abstract mapped x=464
from a 480-wide map to 450 instead of Python's 449 on the 465-wide source;
that extra crop pixel changed `Recently,` to `Recently.`. All 250 NumPy mapping
fixtures pass, and the abstract's 25 boxes, pixel hashes, texts and confidence
values now match the same-board Python run exactly.

CTC confidence preserves NumPy float32 pairwise summation and the explicitly
rounded logsumexp expression, followed by the same retained-frame mean.
A sequential float sum over 18,710 classes inflated the real zh-07 crop's
confidence to 0.912934184; the native result is now exactly the Python value
0.9129102826118469. The 64 Python fixtures cover reduction boundaries,
thresholds, and seven retained frames from the real model output.

Auto classification collects unfiltered PDFium character counts, bounded text,
Unicode-map errors and per-character font names before native-text cleanup.
It applies Python's thresholds without text-density exceptions and uses
ties-to-even rounding for sampled pages. Invalid UTF-8 bytes in font names are
ignored, matching pypdfium2. A separate corpus diagnostic compares the raw
fields as well as the final route; this is independent of Markdown inference.
The 100 original corpus PDFs pass both route and raw-field comparisons,
including bounded text, font counts, mapping errors and image-coverage gates.
The two earlier route differences (`en-10`, `en-13`) were caused by missing
Unicode-map-error checks, with oracle error ratios of 7.69% and 6.59%.

Final table HTML formatting replaces escaped `<eq>` objects at rendering time,
while retaining the original tags in middle JSON. Numeric expressions recover
their readable text, including the reference's safe LaTeX operators; structural
formulas receive `\\(...\\)` delimiters and surrounding spaces. The checks use
86 actual Python results, including the zh-11 table that exposed this missing
conversion, escaped comparisons, multiline formulas and Unicode whitespace.
Numeric classification follows Python 3.14's Unicode 16 decimal ranges.

Horizontal OCR merging preserves Python's `points_to_bbox` corner selection:
left/top from p1, right from p2, and bottom from p3. Using p3.x instead of p2.x
cropped the real en-13 surrogate-objective line to 199 pixels instead of 200.
The slightly skewed DB quad is retained as a regression case. This is separate
from the final published span box, which follows its own reference conversion.

Code bodies preserve every source line and run the same Magika standard_v3_3
classifier as MinerU. Native byte feature extraction, model bytes, label order,
overwrite mapping and per-label confidence thresholds match the reference.
Recognized program code carries its language through visual grouping and renders
without Markdown escaping in a fixed code fence, with each line right-stripped.
Unclassified pseudocode keeps ordinary Markdown and hard line breaks. The model
is embedded in the native library, with no Python runtime call.

List/index decisions concatenate individually Unicode-stripped TEXT spans only;
inline equations do not participate in language, punctuation or numeric boundary
tests. Python's Unicode digit rules, mutually exclusive right-edge counters,
ordinary indented-list starts and single-line index handling are also preserved.
Independent reference fixtures cover 320 mixed-span/geometric cases and 33 code
classification/rendering cases, including multiple languages, pseudocode, short
inputs, long inputs, whitespace and confidence fallbacks. A replay of 1,347 real
paragraphs from 26 documents (247 pages) matches text and merged line counts.

The merge pass keeps index and list categories distinct, applies Unicode digit
and uppercase checks to continuation starts, and implements the vertical-text
merge axis and final normalization to ordinary text. Another 240 generated
document groups (797 paragraphs) exercise mixed categories, heading barriers,
cross-page positions and vertical text through the actual Python `para_split`.

Native fallback OCR is deferred until every page window has been assembled.
Pending crops travel with their spans through block/visual grouping; collection
uses page order, ordinary blocks before discarded blocks, and recursive child
and line order. One recognition call plans batches over the complete document,
then restores private-use text on low confidence and refreshes paragraphs before
formula-number and paragraph finalization. Crops own their pixels, so retaining
a small fallback does not retain the whole rendered page. Code subtype metadata
is classified before fallback OCR, matching the reference stage order.

The en-05 discrepancy demonstrates why this boundary matters: with identical
weights and pixels, the same license crop changes between `1` and `①` when the
recognizer's padded batch width changes. Replaying its five actual fallback
crops in document order reproduces all Python text and confidence values.
Synthetic reference cases also verify discarded-block order, the strict >0.5
threshold, PUA restoration and paragraph refresh without requiring a PDF.

Hyphen continuation tests the next span's normalized first codepoint before
stripping whitespace, using Python's complete Unicode lowercase ranges.
Leading whitespace therefore prevents joining; accented, Greek, Cyrillic and
other Unicode lowercase characters can permit it. Another 170 independent
cases cover five hyphen characters, whitespace, Unicode case and non-text
first spans. The old strip-plus-ASCII rule failed 50 of these cases.

Final paragraph rendering also retains TEXT/equation span types. Ordinary
text is escaped per span before joining; inline LaTeX is copied verbatim.
Literal dollar pairs therefore cannot be mistaken for an equation, backslash
parity resets at the same boundary as Python, and text normalization cannot
rewrite formula contents. The native IR continues to store unescaped text.
Sixty document-independent rendering cases and a replay of 3,325 actual
paragraphs from 31 native/OCR reference documents agree with Python.

Reference table HTML preserves its original Unicode characters before the
same equation-tag formatting as Python. The legacy encoding repair heuristic
can rewrite literal character sequences (for example, `Â±` into `±`) and is
therefore bypassed on reference pages. Twelve additional independent table
cases cover these strings alongside normal Unicode, HTML entities and formulas.
This renderer-only correction leaves native inference objects unchanged; its
regression also compares old and new C++ rendering on actual native table IR.

Visual blocks retain separate Markdown and HTML rendering segments, sorted by
their reading-order index. This reproduces the reference separators before
and after table HTML, OCR captions and each Mermaid fence/body segment, including
the Mermaid body's original trailing newline. The image OCR caption follows the
reference's original text behavior. Sixty independent image/chart/table cases
cover missing images, empty bodies, captions, inverted input order, raw HTML
characters and Mermaid trailing newlines. The old block-level concatenation
failed 45 of these cases; all 60 now match the Python renderer. This change is
confined to internal reference-page Markdown rendering.

Table inline extraction handles both images and formulas with the reference's
center/overlap assignment and clipped integer crop geometry. Images preserve
the original JPEG/base64 data URI and use the reference's virtual 10-pixel token
box for cell matching. OCR detection masks the full image/formula overlap, while
only formula masks split crossing text boxes; recognition reads original pixels.
One hundred twenty synthetic layout/image oracle cases cover overlapping tables,
partially clipped images, invalid boxes, formula enable/disable and mixed tokens.
All encoded bytes, masks, token boxes, confidence values and consumed layout
orders match on both x86 and RISC-V. These tests do not constitute a new full
corpus inference pass.
The complete seven-page zh-01 document, including three tables, was also run
through the new staged native pipeline and binding; its Markdown remains
byte-identical to the same-board Python oracle. This is a single-document
regression and does not establish a full new-version corpus pass.

## Verification scope

Repeated running headers and footers follow the reference duplicate-removal
pass after paragraph finalization and before table merging. The private page
metadata retains the PDF point height and the image-to-point scale, so the
reference's margin decisions are evaluated in the same coordinate system.
Two hundred eighty independently generated Python cases cover this pass.

Native vertical text is assigned from complete PDF text lines before pending
OCR is collected. The median span height, relative vertical-size thresholds,
standard line rotations and overlap assignment match the Python extraction.
One hundred sixty independent oracle cases cover vertical replacement, empty
vertical regions and horizontal/vertical assignment. Extra vertical OCR crops
otherwise change recognition batch padding for unrelated text on other pages.

The private OpenCV 5 rectangle and corner arithmetic permits multiply-add
contraction as in the installed RISC-V Python wheel. Disabling contraction in
the rotating-calipers pass changed 256 of 508 measured rectangles; forcing
corner products through volatile changed 778 of 1,259 independent rectangles'
corners. All 508 rectangle and 1,259 corner cases now match the board Python
float values exactly. The existing half-pixel regression remains enabled.
Tiny differences can cross Clipper's integer conversion or pixel rounding
and alter OCR crops; no recognition thresholds are relaxed to compensate.

With these corrections the actual ten-page en-15 native diagnostic produces
the same 86 pending OCR crops and the same 57,509 Markdown bytes as Python.
The recorded library revision and full-corpus receipts distinguish this
diagnostic from the subsequent public-binding corpus run.

Formula bundle selection follows MINERU_MFR_SCHEDULING and
MINERU_MFR_MODEL_DIR. The archive installs unimernet_hf_small_2503_adaptive,
which is preferred when present (the legacy unimernet_hf_small_2503 directory
is used only when the adaptive bundle is absent). It contains different
weights from the legacy directory and is selected
explicitly, with its encoder, prefill, decode and tokenizer validated together.
Eight same-board formula crops agree in preprocessing and LaTeX independently
on CPU and on SpacemiT EP. The EP audit records execution-provider events for
all three graphs, with no CPU nodes for these samples. A separate complete
seven-page PDF pipeline matches the serial all-EP Python configuration after
table-provider alignment (13,996 UTF-8 Markdown bytes, including three tables).
These component and short-document checks do not establish full-corpus EP
equality. MINERU_PARALLEL_MFR must also match: the Python batch pipeline forces
CPU formula execution when that flag is enabled, even with MFR_ALL_EP set.
The installed service sets MINERU_PARALLEL_MFR=0.

Table classification and wired/wireless RT-DETR respect the configured
provider. CPU sessions retain their reference thread counts. EP sessions are
local to classification or detection and are released before refinement or
another structure detector runs. Independent same-tensor measurements match
the Python raw outputs exactly on each provider; CPU versus EP differed in
1,500 floats for both measured table detectors. The prior unconditional CPU
route could therefore merge different cells despite identical model weights.

OCR detection and recognition use separate local EP sessions, including table
orientation and table OCR. Same-input replay of 23 real OCR runs matches every
raw float between native and Python EP; all 23 runs differ between CPU and EP.
The pinned Python EP per-cell refinement path currently calls a lazy detector
without acquiring its session, catches the resulting exception and leaves the
cells unchanged. Native EP preserves that effective behavior; CPU refinement
remains active. This is compatibility with the pinned oracle, rather than
evidence that the oracle successfully performs EP cell refinement.

Layout detection and reading order likewise acquire one EP session at a time.
Twelve independent same-tensor runs match all native/Python EP floats. Decoded
layouts match on six pages spanning English, Chinese tables and OCR documents.
The former unconditional CPU reading-order route does not reproduce the EP
model's raw scores. CPU mode retains its existing sessions and thread counts.

Flowchart nodes use the reference float32 coordinate division before stable
sorting by the original centers. The later integer box stores independently
truncated width and height, and uses integer center division. Full-image OCR
uses Chinese recognition on three-channel gray pixels; unassigned nodes receive
separate inset ROI OCR. Text belongs to the first containing node. Polyline
clustering, endpoint stitching, edge insertion, inference and Mermaid formatting
follow the reference; structural/syntax diagnostics remain advisory where the
reference accepts the graph. There are 161 independently generated geometry
cases and 2,000 detector-coordinate cases. Replaying recorded oracle OCR also
matches all 15 inset crop pixel hashes and the final real Mermaid string.

DB detection reorders the four rounded corners after scaling and before its
final image-boundary clipping, matching the reference detector filter. Omitting
this pass can turn a small tilted crop by a quarter-turn. That changes recognition
batch sorting and quantized results even for unchanged neighboring crops. The
regressions include 1,144 independent point-order cases and 1,000 DB scaling
cases; matching crop rectangles alone is insufficient.

The isolated v28 build also passes the complete 12-page en-01 document using
the installed new formula bundle and the service's serial EP configuration:
all 79,745 UTF-8 Markdown bytes match, including tables and the flowchart.
Its archive is dc33d2c511d40f2176fe9e8dcbebd0e86b99c27dce256a9aed226b4c6f520f81.
The v28 pass reached four complete documents (43 pages), including en-13 on
the auto/OCR route, before the Magika provider correction superseded it in v30.
Earlier CPU revisions and component replays do not increase a new build's
complete-document coverage.

Magika code-language classification also follows the selected execution
provider. The EP path loads the same embedded ONNX bytes into a local serial
session, including the exclusive/compute thread settings. It propagates EP
errors as the oracle does; the existing CPU exception fallback stays intact.
Thirty independent/real graph inputs match every Python/native EP output
float, while all thirty CPU score arrays differ (their argmax labels match
on these samples). The native v30 embedded-model replay matches all 38 text
features and labels. Profiling records 240 EP node events and no CPU nodes.
This is component evidence; v30 starts a separate complete-document pass.

The oracle's generic CPU OCR session reports automatic thread counts (0/0),
despite MINERU_CPU_INTRA_OP_THREADS=4. On the measured detector region, native
4-thread probabilities differ by at most 2.15e-6, while the thresholded bitmap
and decoded quads agree; automatic/8-thread probabilities agree exactly.
The corpus receipts describe requested settings, not a claim that every
Python session actually uses four threads. CPU and EP evidence stays separate.

Native middle JSON also preserves document title, each page's reference-layout
mode and each source line's list-start flag. These additive metadata fields
retain the exact rendering state; they do not change inference or Markdown.
The full-document native IR replay restores typed blocks and spans and compares
its rendered bytes to the original output. The first main-v19 replay reproduces
the complete nine-page en-05 output (43,888 UTF-8 bytes). Older JSON did not
preserve all line flags, so a failed legacy replay is reported explicitly and
cannot be counted as a verified renderer regression.

Confirmed CPU comparisons include the complete 7-page `zh-01`, complete
12-page `en-01`, complete `zh-02/03/04` (28 pages), six further document first pages, a Chinese first page using
OCR, and three genuinely scanned pages from `en-15` using OCR. These checks
do not establish equality for the entire 100-document, 959-page corpus.
Broader corpus validation remains in progress. SpacemiT EP equality also
requires separate checks; CPU results do not establish it.

The cumulative full-document evidence through revision v7 includes complete
`en-01` and `zh-01` through `zh-10`: 11 documents, 113 pages in total.
An independent replay of 13 documents (128 pages) matches all 610 paragraph
texts and merged line counts. Replay restores heading types before paragraph
processing because serialized middle JSON has already normalized them to
`title` in the later title stage. Different candidate revisions are tracked in the
per-document receipts; this cumulative count is not a complete corpus pass.

The task-local evidence and resumable corpus tools live in the local
verification workspace of the release, outside this repository. Test tools
call Python only as an independent oracle, outside the native runtime.
