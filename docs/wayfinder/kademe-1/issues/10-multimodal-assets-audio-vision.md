# Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring

Type: task
Status: resolved
Blocked by: 09

## Question

Waiting on [Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog](09-requirements-and-es-en-dataset.md).

Create the offline multimodal asset pipeline and ML scorers backing the `100` Spanish `Target Word`s:

- Generate `100/100` consistent Spanish `.wav` pronunciation recordings (`web/static/audio_es/`) and `100/100` clear vector/raster illustrations (`web/static/visual_es/`) covering all 6 catalog topics.
- Implement `src/vision_embeddings.py` extracting classical Computer Vision visual feature descriptors over all 100 illustrations, computing Cosine Similarity & k-NN hard-negative `Visual Distractor` lists (plus 2D projection coordinates for visual cluster visualization), and saving `outputs/v2_models/vision_embeddings_100.joblib`.
- Install/verify local offline speech recognition (`faster-whisper` `tiny` multilingual with `language="es"`) and implement `src/speech_scoring.py` combining ASR transcript check + `MFCC-DTW` acoustic similarity against reference Spanish `.wav` files into a transparent `Pronunciation Score`, backed by deterministic unit tests.

## Answer

Completed on `2026-11-28`:

1. **`100/100` Spanish Audio Recordings ([`src/generate_spanish_audio.py`](../../../../src/generate_spanish_audio.py))**:
   - Synthesized `100/100` native Spanish pronunciations via `edge-tts` (`es-ES-ElviraNeural`) and resampled via `PyAV` into `16,000 Hz` mono `16-bit` PCM `.wav` files under `web/static/audio_es/` (`min = 0.324 s`, `max = 0.886 s`, non-silent RMS verified).
2. **`100/100` Illustrations & `359`-Dim CV Visual Embeddings ([`src/generate_spanish_visuals.py`](../../../../src/generate_spanish_visuals.py), [`src/vision_embeddings.py`](../../../../src/vision_embeddings.py))**:
   - Generated `100/100` text-free SVG illustrations (`80` emoji cards + `20` topic-custom vector cards across `6` topics, zero word text leaks) under `web/static/visual_es/`.
   - Extracted **`359`-dimensional CV descriptors** (`128` HSV color histogram + `128` 4×4×8 HOG gradient orientation + `96` 4×4 RGB mean/std moments + `7` Hu invariant shape moments) over `128 × 128` rasterizations, L2-normalized with `StandardScaler`, computed `100 × 100` Cosine Similarity (`min = -0.5047`, `median = -0.0698`, `max = 0.9711`) and 2D PCA coordinates (`0.3037` explained variance), and saved `outputs/v2_models/vision_embeddings_100.joblib` + `vision_embeddings_audit.json` (verified hard distractors: `gato → ['perro', 'cerdo', 'pollo']`, `camisa → ['abrigo', 'zapato', 'botas']`).
3. **Offline Spanish Speech Scoring ([`src/speech_scoring.py`](../../../../src/speech_scoring.py))**:
   - Installed `faster-whisper` (`1.2.1`) + `edge-tts` (`7.3.1`), cached multilingual `tiny` `int8` weights locally under `.gitignore`d `outputs/v2_models/whisper_cache/` (`local_files_only=True` at runtime).
   - Combined Spanish normalization (diacritic folding, optional article stripping, Spanish abbreviation mapping like `dr → doctor`) + `13`-coefficient CMVN `MFCC` + Sakoe-Chiba `DTW` (`scale = 0.35`, yielding `1.0` self-similarity vs. `0.137–0.169` on distinct words) into blended `Pronunciation Score = 0.65 * transcript + 0.35 * acoustic`.
4. **Unit Tests (`src/test_multimodal_assets.py`)**:
   - `Ran 4 tests ... OK` covering all `100` WAVs, all `100` SVGs, unit-norm `100 × 359` embeddings + distractor selection, offline Whisper + MFCC-DTW self-match pass (`gato`, `manzana`, `agua`, `telefono`, `cafe`, `doctor`), cross-word rejection (`gato` vs `elefante`), and silence handling.
