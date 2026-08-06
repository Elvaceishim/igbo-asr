# PS. This project began in June 2026, during the Arm Create: AI Optimization Challenge period.

# Olu Igbo

_"Olu Igbo" — Igbo Voice._

An offline, on-device speech recognition system for the Igbo language, built for the Arm Create: AI Optimization Challenge 2026, Mobile AI track.

## Why I built this

I'm a native Igbo speaker, and there's no real on-device speech-to-text tool for my language. Not on phones, not anywhere that doesn't ship your voice off to the cloud first. With 35+ million Igbo speakers and a language that's officially endangered according to UNESCO, that gap felt worth closing. Not with a cloud API wrapper, but with a model that actually runs on the kind of phone most Igbo speakers carry: mid-range Android, no NPU, no GPU acceleration, just a CPU and ONNX Runtime.

This project fine-tunes Whisper Small for Igbo, exports it as a three-stage ONNX pipeline, and runs it fully on-device on a phone with a five-year-old mid-tier chip, a Redmi Note 10 (Snapdragon 678). This device is deliberately chosen because if it works there, it works on most phones in the hands of the people who'd actually use it.

## Results

| Metric                                              | Value                                                           |
| --------------------------------------------------- | --------------------------------------------------------------- |
| **Word Error Rate (FLEURS Igbo test, 969 samples)** | **41.95%** (down from 68.95% baseline)                          |
| Model size on disk (on-device)                      | 319 MB (93 MB encoder + 54 MB cross-attention + 172 MB decoder) |
| End-to-end latency (short utterance)                | **~1.2 s** (was ~6–8 s — see optimization below)                |
| Decoder throughput                                  | ~20 tokens/second (Snapdragon 678, CPU-only)                    |

These are not estimated numbers. They are real numbers, measured directly on-device with `System.nanoTime()` instrumentation around each inference stage.

**How WER got here:** 68.95% (zero-shot baseline) → 62.45% (LoRA on FLEURS + Common Voice) → 48.58% (warm-start full fine-tune) → **41.95%** (+ ~25k utterances of NaijaVoices read speech). The deployed model is [`theelvace/whisper-small-igbo-25k`](https://huggingface.co/theelvace/whisper-small-igbo-25k). Full story in [Training methodology](#training-methodology).

## Architecture

Whisper's standard encoder-decoder architecture doesn't export cleanly to a single ONNX graph for streaming and on-device generation. The decoder needs to attend to fixed encoder output across many autoregressive steps, and naively re-running the full encoder-decoder stack per token is far too slow for a mobile CPU. I split inference into three stages:

```
Audio → Mel spectrogram → [Encoder] → [Cross-attention init] → [KV-cache decoder loop] → Text
```

1. **Encoder** (93 MB, INT8): The encoder converts the 80×3000 mel spectrogram into 1500×768 hidden states. It runs once per utterance.
2. **Cross-attention initializer** (54 MB, kept FP32 deliberately — more on why below): It pre-computes the cross-attention key/value cache from the encoder output. Also runs once per utterance.
3. **KV-cache decoder** (172 MB, INT8): This greedy-decodes one token at a time, reusing both the pre-computed cross-attention cache and a growing self-attention cache, so each step only processes a single new token rather than the whole sequence so far. Because the cross-attention K/V are constant across steps, the decoder outputs only the self-attention cache and the app reuses the cross tensors. This is a change that cut per-token time ~10× (see On-device benchmarks).

Mel spectrogram extraction runs on-device in Kotlin (`computeLogMel` in `MainActivity.kt`). Getting it numerically identical to Whisper's reference was the subtlest correctness problem in the project: a first from-scratch implementation drifted enough to derail the decoder's cross-attention, so I initially offloaded it to a local server running the same `transformers` feature extractor the model was trained with. I later traced the drift to three specific mismatches:

1. Using the **magnitude spectrum instead of power**.
2. **Framing without the centered/reflect-padded STFT** (which also produced the wrong frame count).
3. A triangular filterbank **missing Slaney mel-scale normalization**.

I fixed all three.

The corrected Kotlin mel now matches the `transformers` extractor to ~1e-5 (verified in `mel_parity.py`), so the entire pipeline runs on-device with nothing offloaded.

### A bug worth describing

I think it's important to mention that while re-exporting the decoder after a later training run, I hit a failure mode where the model would generate plausible-looking but completely wrong tokens. These tokens were not garbage, they were just wrong, which made it far harder to spot than an obvious crash. After systematically comparing PyTorch's layer-by-layer outputs against the ONNX export's outputs (binary search through the 12 decoder layers), I found it: my decoder wrapper returned `tuple(all_keys) + tuple(all_values)`, but I'd declared the ONNX output names as `[k0, v0, k1, v1, ...]`. ONNX zips declared output names to the returned tuple positionally, with no validation. Every name from that point on was silently off by one layer. The fix was building the output tuple in the same interleaved order as the declared names. I'm including this because it's the kind of bug that produces numerically plausible, and not obviously broken output.

## Training methodology

**Base setup:** LoRA fine-tuning (r=32, alpha=64, targeting `q_proj`/`v_proj`) on Whisper Small, using `<|yo|>` (Yoruba) as a language-token proxy since Igbo isn't in Whisper's native 99 languages.

**Data:** I started with FLEURS Igbo (2,839 train examples). Then I added Common Voice Igbo via the `benjaminogbonna/nigerian_common_voice_dataset` HuggingFace mirror (4,571 train examples). Together, they brought the combined training set to 7,410 examples. This combination took WER from 68.95% → **62.45%**. The WER was never trusted from validation loss alone, it was verified on the full FLEURS test set after every training run.

**What I tried that didn't work:** I sourced IgboSynCorp, a 40-hour annotated Igbo speech corpus from the University of Ibadan and Afe-Babalola University, built from oral narrative recordings across five Southeast Nigerian states. I then wrote an ELAN (`.eaf`) parser using `pympi` to extract 2,962 clean, timestamp-aligned speech segments from the raw recordings. This is a reusable pipeline for anyone working with linguistic ELAN-annotated audio corpora. Merging this into training, with FLEURS oversampled 2x to counteract domain dilution, it consistently _regressed_ FLEURS test WER (63.99% and 63.54% in two separate trials) rather than improving it.

My read on this: IgboSynCorp's oral-narrative recording style is acoustically and stylistically distant enough from FLEURS' read-speech style that training on it pulls the model away from the specific distribution it's evaluated against, even though the data itself is clean and the extraction pipeline worked correctly. I kept the verified 62.45% model rather than ship a result that looked better on training metrics but tested worse. I've included the [IgboSynCorp extraction code](igbosyncorp_extraction/extract_segments.py) in this repo since the corpus itself is a real resource for future Igbo NLP work, even though it didn't help this specific benchmark.

**Full fine-tune + NaijaVoices:** With the 62.45% LoRA baseline established, I switched to a warm-start full fine-tune where I merged the adapter into the base model, then fine-tuned the whole network. The inference model stays the same size (still whisper-small and on-device-safe), but a full network has far more capacity than a 3.5M-parameter adapter. With SpecAugment added and checkpoints selected on FLEURS _validation_ (not test, to avoid fitting the reported number), this reached **48.58% on the FLEURS test set**. Then I streamed in **NaijaVoices** ([`naijavoices/naijavoices-dataset`](https://huggingface.co/datasets/naijavoices/naijavoices-dataset)), a ~600-hour Igbo read-speech corpus. 10k utterances took it to 42.75% validation; and scaling to **~25k utterances reached 40.02% validation / 41.95% on the held-out FLEURS test set**. This is the model I deployed. Unlike IgboSynCorp, NaijaVoices is domain-compatible with FLEURS and helped from the first epoch. (A follow-up pass that heavily oversampled FLEURS to chase the last two points just overfit at 40.62% validation, so I kept the 25k model.) Training code: `training/train_full_finetune.py`.

**Hard lessons I learned:**

- Never set `forced_decoder_ids` during training. Set it only at inference. Setting it during training corrupted an entire run (115% WER) before I caught it.
- Always verify WER on the full FLEURS test set before pushing any model. val_loss is not a reliable proxy.
- ONNX decoder output tensors must be interleaved per-layer, not grouped by type, or the export silently mislabels outputs.

## On-device benchmarks & optimization

I measured he benchmarks on a Redmi Note 10 with Snapdragon 678 and CPU-only ONNX Runtime, and instrumented directly in the app with `System.nanoTime()`. The headline optimization takes a short utterance from ~6–8 s to **~1.2 s**:

| Stage                                 | Fixed 30 s window | Variable 5 s window | Speedup |
| ------------------------------------- | ----------------- | ------------------- | ------- |
| Mel extraction (on-device Kotlin DFT) | ~700 ms           | ~130 ms             | ~5×     |
| Encoder inference                     | ~3900 ms          | ~405 ms             | **~9×** |
| Cross-attention init                  | ~900 ms           | ~130 ms             | ~7×     |
| Decoder, per token                    | ~99 ms            | ~44 ms              | ~2×     |
| **Total (short utterance)**           | **~6–8 s**        | **~1.2 s**          | **~6×** |

Variable-window figures are the median of five back-to-back runs at steady state. The first transcription after launch pays a one-time warmup (mel ~320 ms, cold JIT/allocation) before settling to the numbers above; the decoder per-token cost is stable across runs while total latency scales with how many tokens the utterance produces.

### 1. Content-aware variable-length encoding (main win)

Whisper always processes a fixed 30-second window (3000 mel frames), no matter how long you actually spoke, so a 4-second utterance wastes ~85% of the encoder's compute on padded silence. I made the whole pipeline **length-aware**: measure the audio, pad only to the nearest small window (5/10/15/20/30 secs), and encode just those frames. Encoder cost scales with sequence length, so a 5 seconds clip encodes 250 frames instead of 1500. And because the cross-attention initializer and the decoder's cross-attention both operate over the encoder output, they speed up too. **~6× lower end-to-end latency, no accuracy loss** (verified token-for-token against the full-window pipeline at both 5 s and 30 s).

This required exporting all three ONNX stages with dynamic sequence-length axes, including a custom encoder wrapper that slices Whisper's fixed 1500-position embedding to the actual length, and preserving those dynamic axes through INT8 quantization, which `onnxslim` and `quantize_dynamic` both silently bake back to 3000 if you let them.

### 2. Execution-provider evaluation (measured)

Before optimizing the algorithm, I benchmarked ONNX Runtime's Arm acceleration paths on the encoder:

| Execution provider            | Encoder latency |
| ----------------------------- | --------------- |
| Default CPU (MLAS / Arm NEON) | 3912 ms         |
| CPU + graph-opt + all cores   | **3685 ms**     |
| XNNPACK                       | 3966 ms         |
| NNAPI                         | 5230 ms         |

The tuned CPU path won: XNNPACK was flat and **NNAPI regressed 34%**. An INT8 dynamic-quantized graph falls back to CPU for unsupported ops and pays partitioning overhead, and the 678's NNAPI driver is weak. So the real win had to come from reducing compute (variable-length encoding), not hardware offload. The app ships the tuned CPU config.

### 3. Cross-attention tensor reuse (crash fix + ~10× decoder)

The decoder had been rebuilding ~110 MB of cross-attention input tensors on every token. Those K/V are constant across decode steps, so building them once and reusing them eliminated intermittent out-of-memory crashes and cut per-token decode time ~10×.

**Model size:** 319 MB on-device (93 + 54 + 172 MB), down from Whisper Small's ~970 MB. That's ~3× via INT8 quantization. The cross-attention initializer is kept FP32 deliberately as the INT8 there introduced enough numerical drift to derail decoder attention entirely.

## Setup instructions

### Requirements

- Android device, API 26+ (tested on Redmi Note 10, Snapdragon 678)
- Python 3.12 with `torch`, `transformers`, `peft`, `onnxruntime` (only needed to reproduce training/export, not to run the app)

### Running the app

1. Clone this repo
2. Download the three INT8 ONNX models into `android/app/src/main/assets/` (they're gitignored due to size):
   ```bash
   cd android/app/src/main/assets
   base=https://huggingface.co/theelvace/whisper-small-igbo-25k/resolve/main/onnx
   for f in whisper_encoder_int8.onnx whisper_cross_attn_init_int8.onnx whisper_decoder_kvcache_int8.onnx; do
     curl -L -O "$base/$f"
   done
   ```
3. Build and install the Android app via Android Studio
4. Hold the record button, speak Igbo and release

Everything runs on-device. No server or network connection is required.

### Reproducing the model

Training and evaluation code is in `/training`, and ONNX export/quantization code is in `/export`. The deployed model is [`theelvace/whisper-small-igbo-25k`](https://huggingface.co/theelvace/whisper-small-igbo-25k) (full fine-tune); the original 62.45% LoRA adapter is at [`theelvace/whisper-small-igbo`](https://huggingface.co/theelvace/whisper-small-igbo).

> **Export note:** the ONNX export scripts must run on the pinned stack (`torch==2.2.2`, `transformers==4.46.3`). Newer versions switch `torch.onnx` to a different exporter (writes weights as external data) and reject the legacy KV-cache format the decoder export relies on. `export/test_parity_kvcache.py` verifies the exported INT8 pipeline reproduces PyTorch token-for-token before deployment.

## Honest Limitations

- **41.95% WER, down from a 68.95% zero-shot baseline.** This is a real, held-out number, not a polished demo statistic. Short, clear utterances transcribe well. Longer or more complex sentences show the model's true error rate. I'd rather report this accurately than imply more than the model delivers.
- **Live microphone audio is harder than clean test-set audio.** The 41.95% is measured on FLEURS studio recordings. This means that real phone-mic input with background noise and natural pacing performs worse. On long or complex utterances, the model can fail to emit an end-of-sentence token and will stop at the token cap rather than finishing cleanly. Short and clear utterances are the reliable sweet spot.
- **Latency scales with how long you speak.** Content-aware encoding makes a short sentence run in ~1.2 s, but a full 30 s clip still takes several seconds. Further speedups would need hardware offload (NNAPI / GPU-DSP), which regressed on this INT8 graph in our benchmarks.

## What's reusable here, beyond this specific model

- The ELAN/`.eaf` parsing and audio-segmentation pipeline (`/igbosyncorp_extraction`) works for any ELAN-annotated linguistic corpus, not just Igbo
- The three-stage ONNX export pattern (encoder / cross-attention init / KV-cache decoder) is a general technique for getting any encoder-decoder Whisper-family model running efficiently on mobile
- The fine-tuned models and their INT8 ONNX exports are public on HuggingFace for anyone building Igbo language tools

## License

The **code** in this repository is MIT licensed.

**Model weights and training data** carry the licenses of their sources. Honor these if you reuse the fine-tuned model:

- Base model: OpenAI Whisper (MIT)
- FLEURS (CC-BY-4.0), Common Voice Igbo (CC0)
- NaijaVoices (CC-BY-NC-SA-4.0) — **non-commercial, share-alike**. The deployed model (`theelvace/whisper-small-igbo-25k`) is fine-tuned on NaijaVoices, so it inherits that non-commercial/share-alike restriction. The original 62.45% model (`theelvace/whisper-small-igbo`, FLEURS + Common Voice only) is not subject to it.
