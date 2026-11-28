# Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring

Type: task
Status: open
Blocked by: 09

## Question

Waiting on [Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog](09-requirements-and-es-en-dataset.md).

Create the offline multimodal asset pipeline and ML scorers backing the `100` Spanish `Target Word`s:

- Generate `100/100` consistent Spanish `.wav` pronunciation recordings (`web/static/audio_es/`) and `100/100` clear vector/raster illustrations (`web/static/visual_es/`) covering all 6 catalog topics.
- Implement `src/vision_embeddings.py` extracting classical Computer Vision visual feature descriptors over all 100 illustrations, computing Cosine Similarity & k-NN hard-negative `Visual Distractor` lists (plus 2D projection coordinates for visual cluster visualization), and saving `outputs/v2_models/vision_embeddings_100.joblib`.
- Install/verify local offline speech recognition (`faster-whisper` `tiny` multilingual with `language="es"`) and implement `src/speech_scoring.py` combining ASR transcript check + `MFCC-DTW` acoustic similarity against reference Spanish `.wav` files into a transparent `Pronunciation Score`, backed by deterministic unit tests.
