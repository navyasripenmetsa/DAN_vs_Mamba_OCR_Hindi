# Handwriting Recognition: Comparing DAN and Mamba-OCR on Synthetic Hindi Documents

B.Tech Project (GH3), Department of Computer Science & Engineering, IIT Jodhpur

Supervisor: Prof. Gaurav Harit

| Student | Roll No. |
|---|---|
| Jadala Chandana | B23CM1017 |
| Penmetsa Navyasri | B23CS1052 |
| Polimetla Eshikha | B23CS1053 |

This repository accompanies our project report and presentation. We trained and evaluated two end-to-end, segmentation-free recognition models on full-paragraph Hindi (Devanagari) document images:

- **DAN** (Document Attention Network): FCN encoder + Transformer decoder. We used the [official implementation](https://github.com/FactoDeepLearning/DAN).
- **Mamba-OCR**: CNN encoder + bidirectional Mamba connector + autoregressive Mamba (selective SSM) decoder. This is our own implementation, using the `mamba_ssm` library.

Both were evaluated at four target lengths (~100, ~300, ~500, ~700 characters per image).

## Read this first: scope and caveats

- **The data is synthetic and printed-font, not real handwriting.** Text from the AI4Bharat IndicNLP Hindi corpus was rendered with Noto Sans Devanagari using Pillow + libraqm. There is no pen-written handwriting, paper noise, or scan degradation. Results should not be read as performance on real handwritten documents.
- **Mamba-OCR did not learn the task well in our experiments.** Test CER was 76–85%. The comparison is therefore "DAN works, our Mamba-OCR configuration does not yet", not a verdict on SSMs for OCR in general.
- **The "data scarcity" explanation for the Mamba gap is a hypothesis we did not test.** Our experiments do not isolate the cause (candidates include data volume, state compression, architecture and hyperparameter choices, and training budget).
- **The speed comparison is not controlled.** Latencies were measured on Colab GPUs (T4/V100/A100 are listed across the project, and we did not record which model ran on which GPU). Mamba-OCR's outputs are mostly wrong, so its decode lengths may not match DAN's.
- **Single runs only.** No seeds, repeats, or confidence intervals.
- **No train/test overlap check is reported.** Text was sampled from one corpus and rendered in one font and layout. We did not report deduplication between splits.
- **The hyperparameter (OFAT) sweep was planned but not run.**

## Dataset

Synthetic Hindi document images with paired UTF-8 ground-truth text.

Download: [Google Drive folder](https://drive.google.com/drive/folders/1lIoJgo3tkgASpV_UWPDguacu6yWO8Ib5?usp=sharing)

**Construction**

1. Sentences from the AI4Bharat IndicNLP Hindi corpus (~63M sentences) were concatenated until reaching ~100, ~300, ~500 or ~700 characters.
2. Samples containing the Unicode replacement character (U+FFFD) were removed. Zero-width and other formatting characters were kept.
3. Each sample was rendered as an 8-bit grayscale PNG: Noto Sans Devanagari (48 px) for Devanagari, Noto Sans for Latin/digits/symbols, libraqm for Devanagari shaping, 1800 px canvas width, 60 px side padding, greedy line wrapping at 1680 px.
4. Image/label pairing was verified one-to-one; blank, truncated or unreadable outputs were discarded.

**Size** (about 40K images in total)

| Length class | Total | Train | Val | Test |
|---|---|---|---|---|
| ~100 chars | 9,992 | ~8,000 | ~1,000 | 1,000 |
| ~300 chars | 9,998 | ~8,000 | 999 | 1,004 |
| ~500 chars | 9,996 | ~8,000 | 995 | 993 |
| ~700 chars | 9,994 | ~8,000 | 991 | 995 |

## Results

Metrics are Character Error Rate (CER) and Word Error Rate (WER), both Levenshtein-based. WER can exceed 100% because insertions count as errors.

### DAN (official implementation)

| Length | Epochs | Test samples | Test CER | Test WER | Latency / image |
|---|---|---|---|---|---|
| ~100 | 10 | 1,000 | 11.03% | 17.95% | ~1.40 s |
| ~300 | 30 | 1,004 | 0.89% | 2.73% | ~4.02 s |
| ~500 | 30 | 993 | 1.10% | 2.55% | ~6.93 s |
| ~700 | 30 | 995 | 0.36% | 1.11% | ~10.52 s |

Observations from the training logs: for the 300/500/700 runs, error stays on a plateau for roughly the first 12–15 epochs, then drops sharply. The 100-character run was trained for only 10 epochs (versus 30 for the others), so the 100 vs. longer comparison is confounded by training length. We offer a possible explanation for the lower error at longer lengths (more linguistic context), but we did not run an experiment that tests it.

### Mamba-OCR (our implementation)

Configuration: 5-stage CNN encoder (256 channels), 2D sinusoidal positional encoding, 1 bidirectional Mamba connector layer, 4-layer Mamba decoder, d_model 256, d_state 256, expansion 6, d_conv 4, vocabulary 267, AdamW (lr 1e-4, weight decay 0.01), effective batch size 4.

| Length | Epochs | Test CER | Test WER | Final train loss | Final val loss | Latency / image |
|---|---|---|---|---|---|---|
| ~100 | 10 | 85.36% | 107.07% | 0.7412 | 2.1250 | ~0.06 s |
| ~300 | 30 | 81.45% | 98.62% | 0.5310 | 1.8380 | ~0.15 s |
| ~500 | 30 | 78.80% | 96.10% | 0.6210 | 1.6420 | ~0.24 s |
| ~700 | 30 | 76.02% | 93.59% | 0.7450 | 1.7993 | ~0.33 s |

Observations:

- Training loss falls while validation loss rises after the first few epochs (best validation loss at epoch 3, 6 and 21 for the 100, 300 and 700 runs), which indicates overfitting. Reported test numbers come from the final-epoch checkpoint, not the best-validation checkpoint.
- The 700-character test set has 999 images, while DAN's has 995, so the two models were not scored on identical test sets at that length.
- The 700-character loss plot shows an abrupt change near epochs 28–30 (train loss drops, validation loss jumps). We have not investigated the cause.
- The best validation loss for the 500-character run was not logged epoch-by-epoch. The presentation shows an approximate value (about 1.54, epoch 8), which is an estimate, not a recorded number.
- The apparent improvement with length (85% to 76% CER) is small relative to the overall error level and comes from single runs, and the 100-character run used fewer epochs.

### Separate small Mamba-OCR baseline (300-char condition)

This is a different, much smaller experiment from the table above, run on a filtered subset of the 300-character data.

- Data: 4,707 valid pairs retained (of 9,996) after keeping transcripts of at most 300 characters; split 3,765 / 471 / 471 (seed 42). Vocabulary of 217 entries built from training text only.
- Model: d_model 128, d_state 16, expansion 2, decoder depth 2, connector depth 1, batch size 2, **3 epochs**, first 2,000 training examples.
- Result: test CER 79.11%, test WER 152.57% (validation CER 79.19%, WER 152.20%).
- This is a smoke-test-level baseline. The planned one-factor-at-a-time sweep (decoder depth, state size, expansion factor, connector depth) is **not run**, so we cannot say which settings are best.

### Head-to-head

| Length | DAN CER | Mamba-OCR CER | DAN latency | Mamba-OCR latency | Latency ratio |
|---|---|---|---|---|---|
| ~100 | 11.03% | 85.36% | 1.40 s | 0.06 s | ~23x |
| ~300 | 0.89% | 81.45% | 4.02 s | 0.15 s | ~27x |
| ~500 | 1.10% | 78.80% | 6.93 s | 0.24 s | ~29x |
| ~700 | 0.36% | 76.02% | 10.52 s | 0.33 s | ~31.9x |

What we can say: under our setups, DAN was far more accurate than Mamba-OCR at every length, and Mamba-OCR's reported per-image latency was roughly 23–32x lower. What we cannot say: that Mamba-OCR is a practical OCR model (its accuracy is too low), that its latency advantage would hold at matched accuracy, or anything about GPU memory (we did not measure memory).

Theoretical complexity (decoding cost per image, N = output length, Lv = number of visual tokens): DAN is O(N·Lv + N²); Mamba-OCR's recurrent decoder is O(N) in the output length. These come from the architectures, not from our measurements.

## Notebooks (Google Colab)

DAN training notebooks:

| Length | Notebook |
|---|---|
| ~100 chars | [Open](https://colab.research.google.com/drive/1YfnTxT7TPPVEVPjFJigAWtZE8Fb9QcYd?usp=sharing) |
| ~300 chars | [Open](https://colab.research.google.com/drive/1cEa3URtoj5Pmp2V8yzgQJIKYivGr_aUA?usp=sharing) |
| ~500 chars | [Open](https://colab.research.google.com/drive/1s90vMlTWIiIwRMNeLwIm-eK_duFZWZsc?usp=sharing) |
| ~700 chars | [Open](https://colab.research.google.com/drive/1mBvliEyzfFxgPsUstJnBLHj4xg2wMiW2?usp=sharing) |

Mamba-OCR notebooks: `TODO: add links` (100 / 300 / 500 / 700 chars, plus the small 300-char baseline).

## Reproducing

1. Download the dataset from the Drive link above.
2. For DAN, open the matching Colab notebook (it builds on the [official DAN code](https://github.com/FactoDeepLearning/DAN)).
3. For Mamba-OCR, open the corresponding notebook. It requires a CUDA GPU and the official `mamba_ssm` and `causal_conv1d` packages (the notebook stops with an error rather than substituting a non-Mamba fallback).

Software used: Python 3.10+, PyTorch 2.1+, CUDA 12.1+, mamba_ssm 1.2+, causal_conv1d 1.2+, editdistance 0.8+. Hardware: Google Colab (NVIDIA T4 16 GB / V100 / A100 40 GB). Exact package versions were not pinned.

## Repository contents

```
.
├── README.md
├── report/        # BTP_Handwriting_Recognition_Report.pdf
├── presentation/  # BTP_Presentation.pdf
└── notebooks/     # TODO: export of the Colab notebooks (optional)
```

Adjust to match the actual layout.

## Future work

Ideas listed in our report, none of which have been done:

- Run the planned OFAT hyperparameter sweep for Mamba-OCR.
- Test whether more training data or pretraining closes the gap (this would actually test the data-scarcity hypothesis).
- Hybrid SSM-attention decoding and MambaMixer-style 2D token mixing.
- Evaluate on real handwritten Hindi data and on degraded/scanned documents.
- Controlled latency and memory benchmarking on one fixed GPU, with matched output lengths.

## References

1. D. Coquenet, C. Chatelain, T. Paquet. *DAN: A Segmentation-free Document Attention Network for Handwritten Document Recognition.* IEEE TPAMI 45(7), 2023.
2. A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752, 2023.
3. A. Behrouz, M. Santacatterina, R. Zabih. *MambaMixer: Efficient Selective State Space Models with Dual Token and Channel Selection.* arXiv:2403.19888, 2024.
4. Scaling State-Space Models from Lines to Paragraphs (Mamba-based OCR ablation), as cited in our report. `TODO: verify author list and arXiv ID before publishing.`
5. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.

Data source: AI4Bharat IndicNLP Hindi corpus. Fonts: Noto Sans / Noto Sans Devanagari.

## Acknowledgements

We thank Prof. Gaurav Harit for his guidance, and the authors of DAN for releasing their code.

## License

`TODO: choose a license for your own code and check the licenses/terms of the IndicNLP corpus, Noto fonts and the DAN repository before redistributing anything.`
