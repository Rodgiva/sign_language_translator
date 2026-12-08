# Signs to Sentences

Real-time American Sign Language recognition from a webcam, turned into fluent
English by a locally hosted language model.

A sequence of ASL glosses is not an English sentence: ASL has no articles, no
copula, and places time markers first. A classifier can name the signs; it
cannot write the sentence. This project does both, in four stages.

```
webcam ──▶ MediaPipe ──▶ 223-D features ──▶ GRU / ST-GCN ──▶ LLM ──▶ English
             landmarks     body-centred        gloss + top-3     Qwen 3.5 4B
```

---

## Results

Trained and evaluated on [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/)
(Microsoft), with **signer-disjoint** train / validation / test splits — no
signer appears in two splits, so the test score measures generalisation to a
person the model has never seen.

| Model | Parameters | Test top-1 | Test top-5 |
|---|---|---|---|
| Bidirectional GRU | 3.26 M | 60.50 % | 81.92 % |
| Bidirectional LSTM | 4.1 M | 59.26 % | 80.89 % |
| ST-GCN | 3.60 M | **61.55 %** | **82.58 %** |

1 200 glosses · 17 672 training sequences · 14 434 test sequences · 52 signers.
Published baselines on the full 2 731-gloss set sit at roughly 63 % top-1.

### What the comparison showed

The three models land within 2.3 points of each other, and the two best within
one point — well inside the 0.41 % standard error. Two findings follow.

**Hand-crafted geometry and an explicit skeleton encode the same information.**
The ST-GCN discards 52 of the 223 features (the 48 wrist-to-face displacement
vectors and the 4 detection flags have no place in a graph formalism) and
receives the body's topology as prior knowledge instead. It performs marginally
better. The two approaches are substitutable, not complementary.

**The ceiling is in the representation, not in the classification.** A model
trained on 112 glosses scores 61.87 %, against 61.55 % on 1 200 glosses —
removing 90 % of the classes changes nothing measurable. The remaining errors
are not confusions between many candidates; roughly a third of the sequences
simply do not carry the information needed to identify the sign.

The confusion matrix says where it is lost: `TWO → THREE` (54 %),
`MOUTH → LIPS` (64 %), `NEEDLE → INJECT` (45 %). Every one of these pairs shares
its location and its movement, and differs only in handshape. Hands are detected
on 1.05 frames per frame on average — the detection *rate* is fine — but the 21
landmarks per hand are not precise enough to count extended fingers. Cropping
and upscaling around the wrists, which the pose detector locates reliably, is the
identified next step.

---

## Install

Python 3.12.

> **`requirements.txt` is a reference snapshot, not an installer.** It records
> the exact environment this project was developed and measured in, down to
> `torch==2.14.1+cu130` — a CUDA 13.0 build that does not exist on PyPI and is
> tied to one specific driver version. `pip install -r requirements.txt` will
> fail on any machine, including an identical one. Read it to know what was
> used; install with the steps below.

Install torch **first and on its own**. Which command depends on your hardware,
so pick the matching line from the selector at
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) —
the index URL encodes the CUDA version, `cu130` here, and you need the one that
matches your driver:

```bash
# NVIDIA GPU — replace cu130 with the version the selector gives you
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# No NVIDIA GPU: Intel or AMD graphics, Apple Silicon, a server, a CI runner
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then everything else:

```bash
pip install mediapipe opencv-python numpy scikit-learn tqdm tensorboard gradio ipykernel
```

Two traps worth knowing:

- **Never add `--extra-index-url` to the torch command.** pip will find a
  CPU-only build on PyPI, consider it a valid candidate, and silently install it
  instead of the CUDA one. You end up with a working import and no GPU.
- **Install torch before mediapipe.** mediapipe caps pillow at 12.3.0, and
  resolving that constraint after torch is already pinned can downgrade it.

### Do you need a GPU?

| | GPU required |
|---|---|
| Webcam demo (`sign_reader.py`) | no — the classifier is 3.3 M parameters and the three MediaPipe detectors run on CPU anyway |
| Test evaluation (`eval_test.py`) | no, a few minutes on CPU |
| Training (`train.py`) | in practice yes — a few minutes per epoch on GPU against hours on CPU |
| Feature extraction (`video_extracter.py`) | no — CPU-bound, 8 worker processes |

Every script selects the device with
`torch.device("cuda" if torch.cuda.is_available() else "cpu")`, so a CPU-only
install runs the demo without any change.

### MediaPipe models

Not in the repository. Download the three task bundles into `landmarks/`:

```bash
mkdir -p landmarks && cd landmarks
curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
curl -O https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
curl -O https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

This project uses **MediaPipe 1.2.2**, where the legacy `mp.solutions` API has
been removed entirely. Only `mediapipe.tasks` exists, which makes most tutorials
found online obsolete.

### Trained checkpoints

The nine checkpoints are published as assets on the
[latest release](../../releases/latest), not committed to the repository. Drop
them into `models/`:

```
models/model_gru_1000.pt        1 200 glosses, the measured reference
models/model_stgcn_1000.pt      1 200 glosses, best test score
models/model_gru_100_demo.pt    112 glosses, 44 signers, for the live demo
...
```

Naming is `model_<arch>_<vocab>.pt`, with a `_demo` suffix for the checkpoints
trained with the test split folded in. Every checkpoint carries its own
architecture, class list and normalisation statistics, so the scripts need no
extra configuration to load any of them.

### Language model

The generative stage talks to a local [Ollama](https://ollama.com) server over
HTTP. No API key, no account, no data leaving the machine.

```bash
ollama pull qwen3.5:4b
ollama list                                    # starts the server if it is down
ollama run qwen3.5:4b "say hi" --think=false   # loads the model into memory
```

`qwen3.5:4b` needs about 3.3 GB and is the default. Pick another size to match
your machine and set it in `sign_lang/llm.py`:

```python
MODEL = "qwen3.5:4b"            # ~3.3 GB — default, the one measured here
HOST = "http://localhost:11434"
```

Smaller models degrade noticeably on this task: it asks the model to pick one
candidate per sign, discard the alternatives, and write fluent English, and that
combination is already at the limit of a 4B model (see Known limitations).
Larger ones are worth trying. Ollama falls back to CPU when there is not enough
VRAM, which works but adds several seconds per sentence.

If the demo prints `[llm unavailable: ... 10061 ...]`, the server is simply not
running — `ollama list` starts it. The model unloads from memory after a few
idle minutes, so run the `ollama run` warm-up line just before a live demo or
the first sentence will wait for the load.

---

## Run

**Live webcam demo** — the only command needed to see the whole pipeline:

```bash
python sign_reader.py gru 100_demo
```

Each sign is segmented automatically from hand presence. A sentence is sent when
both wrists stay below the hips for about 1.2 seconds, or on `SPACE`. `q` quits.

**Evaluate a checkpoint on the test split:**

```bash
python eval_test.py stgcn 1000
```

**Train** (requires the extracted features, see below):

```bash
python train.py stgcn 1000      # measurable: signer-disjoint splits
python train_demo.py gru 100    # demo model: test folded into training
```

**Extract features from the dataset** (~7 h for 1 000 words on 8 workers):

```bash
python video_extracter.py train 1000
python video_extracter.py val 1000
python video_extracter.py test 1000
```

---

## Layout

```
sign_lang/
  data.py          feature layout, extraction, segmentation, MediaPipe access
  model.py         SignGRU (gru | lstm), ST-GCN and its graph topology
  llm.py           gloss sequence -> English sentence, via Ollama
video_extracter.py videos -> .npy, 8 worker processes, resumable
train.py           .npy -> models/model_<arch>_<vocab>.pt
train_demo.py      same, with the test split folded into training
eval_test.py       test evaluation + confusion matrix
sign_reader.py     real-time webcam loop, segmentation, LLM stage
models/            trained checkpoints — see Releases
confusions/        confusion matrices — written by eval_test.py
landmarks/         MediaPipe .task bundles — see Install
features_<n>/      extracted .npy — tens of GB, regenerated by video_extracter.py
```

Only the source is in the repository. The dataset, the extracted features, the
MediaPipe bundles and the trained checkpoints are all fetched separately, which
keeps a clone under a megabyte.

---

## The feature vector

One 223-dimensional `float32` vector per frame, stored as `(T, 223)` arrays
where `T` is the length of the active span.

| Columns | Content | Size |
|---|---|---|
| 0 → 125 | 2 hands × 21 landmarks × (x, y, z) | 126 |
| 126 → 170 | 15 upper-body pose joints × (x, y, z) | 45 |
| 171 → 218 | 24 wrist-to-face-anchor vectors × (dx, dy) | 48 |
| 219 → 222 | detection flags: left, right, face, pose | 4 |

Coordinates are **not** image coordinates. The origin is the shoulder midpoint
and the unit is one shoulder width, so the same sign produces the same numbers
regardless of the signer's distance from the camera, position in the frame, or
size.

Three design decisions worth naming:

**The face anchors.** ASL distinguishes signs by where they are articulated
relative to the face — same handshape, same movement, at the forehead or at the
chin, and it is MOTHER or FATHER. Encoding the wrist-to-anchor displacement
explicitly puts that distinction in two numbers instead of leaving the model to
infer it from two distant groups of coordinates.

**The detection flags.** A missing hand writes 63 zeros, and zero in this frame
is the shoulder midpoint — a perfectly valid position. The flag distinguishes
*absent* from *resting on the sternum*.

**Labels never come from the filesystem.** Folder names are sanitised
(`HURDLE/TRIP1` becomes `HURDLE_TRIP1`), which is not an injective
transformation, so every label is read from `manifest_<split>.csv`.

---

## Known limitations

**The generative stage is not reliable yet.** It receives the three best
hypotheses per sign rather than the single best, because top-1 accuracy is 62 %
while top-5 reaches 86 % — the correct sign is usually among the candidates, and
sentence-level coherence can recover it. In practice a 4-billion-parameter model
handles the three constraints at once — pick one candidate per sign, discard the
other two, write fluent English — only about two thirds of the time. Its typical
failure is to use a second-ranked candidate as an *extra* word rather than as an
alternative. Splitting the task into two calls, one for disambiguation and one
for generation, is the planned fix.

**The 1 000-word vocabulary is randomly sampled** (seed 0), so it lacks the
pronouns and common verbs a demo sentence needs. A hand-written word list would
produce far better sentences.

**Data augmentation is not implemented.** With about 30 examples per class it is
the largest identified lever and remains unexploited.

**No test set for the demo checkpoints.** `train_demo.py` folds the test split
into training to maximise signer diversity, which matters when the signer is
someone the model has never seen. Those checkpoints cannot be measured; every
figure quoted above comes from `train.py`.

---

## Stack

Python 3.12 · PyTorch 2.14 (CUDA 13.0) · MediaPipe 1.2.2 · OpenCV 5.0 ·
Ollama with Qwen 3.5 4B · NumPy 2.5

Trained on a single RTX 3060 Laptop, 6 GB VRAM.
