# Khmer Automatic Speech Recognition for E-Commerce

Fine-tuning Khmer Automatic Speech Recognition (ASR) for real-world online-shopping conversations using **Qwen3-ASR-0.6B-Khmer** and **Low-Rank Adaptation (LoRA)**.

## Overview

In Cambodia, buyers and sellers frequently communicate through voice messages on Telegram, Facebook Messenger, and Instagram. These recordings contain spontaneous Khmer speech, background noise, spoken prices, regional accents, and Khmer-English code-switching.

General-purpose speech recognition models can struggle with this type of conversational audio. This project investigates how domain-specific data preprocessing and parameter-efficient fine-tuning can improve Khmer speech recognition for e-commerce conversations.

## Key Results

The evaluated model was tested on 205 previously held-out voice clips.

| Metric | Base Model | Fine-Tuned Model | Improvement |
|---|---:|---:|---:|
| Character Error Rate (CER) | 59.9% | **30.3%** | 49% reduction |
| Word Error Rate (WER) | 79.5% | **40.4%** | 49% reduction |

**Additional findings:**
- Improved transcription results on 191 out of 205 test clips.
- Fine-tuned only 6.65 million parameters, representing **0.84%** of the model's total parameters.
- Produced a compact LoRA adapter of approximately **27 MB**.
- Fine-tuned CER: 30.3% (95% bootstrap confidence interval: 27.0%–33.8%).

## Project Objectives

- Develop a standardized dataset processing pipeline for conversational Khmer audio.
- Improve Khmer ASR performance on real-world online-shopping conversations.
- Apply LoRA to fine-tune a pretrained speech recognition model efficiently.
- Evaluate model performance using CER, WER, and inference speed.
- Analyze the remaining transcription errors and identify areas for improvement.

## Dataset

The benchmark uses **2,043 human-verified Khmer voice-note clips** collected from:

- Telegram
- Facebook Messenger
- Instagram

### Dataset Split

| Dataset | Number of Clips | Percentage |
|---|---:|---:|
| Training | 1,634 | 80% |
| Validation | 204 | 10% |
| Testing | 205 | 10% |
| **Total** | **2,043** | **100%** |

The dataset contains conversational topics such as:
- Product inquiries and availability
- Clothing sizes and colors
- Prices and quantities
- Delivery arrangements
- Payment confirmations

### Audio Standardization

All audio recordings were standardized to:

- Sample rate: 16 kHz
- Channels: Mono
- Bit depth: 16-bit PCM
- Format: WAV

## Methodology

The project follows a data engineering and model fine-tuning workflow.

### 1. Data Collection and Annotation

- Collect voice messages from three social messaging platforms.
- Consolidate audio files and metadata.
- Verify transcripts through human annotation.
- Filter unsuitable audio recordings.

### 2. Audio Preprocessing

- Convert recordings into standardized 16 kHz mono WAV files.
- Perform audio quality checks.
- Verify audio-manifest alignment and remove duplicate recordings.

### 3. Khmer Text Normalization

A deterministic seven-stage text normalization pipeline was developed to standardize Khmer transcripts.

Key operations include:

- Unicode NFC normalization and canonical character ordering.
- Spoken number and currency expansion into Khmer words.
- Punctuation normalization and removal.
- Standardization of colloquial Khmer expressions.
- Phonetic transliteration of English loanwords into Khmer script.
- Use of a **137-entry English-to-Khmer lexicon**.

### 4. Model Fine-Tuning

The project uses the pretrained **Qwen3-ASR-0.6B-Khmer** model.

Instead of updating all model parameters, Low-Rank Adaptation (LoRA) was applied to attention projection layers.

| Configuration | Value |
|---|---|
| Base Model | Qwen3-ASR-0.6B-Khmer |
| Fine-Tuning Method | LoRA |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Trainable Parameters | 6,651,904 |
| Trainable Parameter Ratio | 0.84% |
| Adapter Size | Approximately 27 MB |
| Training Hardware | NVIDIA L4 GPU |

Training also used audio augmentation, including speed perturbation, random gain adjustment, and additive noise.

### 5. Model Evaluation

The base and fine-tuned models were evaluated on the same held-out test set.

Evaluation metrics:
- **Character Error Rate (CER):** Measures character-level transcription errors.
- **Word Error Rate (WER):** Measures word-level transcription errors after Khmer word segmentation.
- **Real-Time Factor (RTF):** Measures inference time relative to audio duration.

Bootstrap resampling with 5,000 iterations was used to estimate 95% confidence intervals.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Speech Recognition | Qwen3-ASR-0.6B-Khmer |
| Fine-Tuning | LoRA |
| Audio Processing | WAV, 16 kHz PCM |
| Text Processing | Unicode normalization, Regex |
| Evaluation | CER, WER, Bootstrap Confidence Intervals |
| Training Hardware | NVIDIA L4 GPU |

## Project Workflow

```text
Voice Data Collection
        |
        v
Audio Consolidation & Verification
        |
        v
Audio Preprocessing
(16 kHz, Mono, WAV)
        |
        v
Khmer Text Normalization
(7-stage Pipeline)
        |
        v
Dataset Preparation
(80% / 10% / 10%)
        |
        v
Qwen3-ASR-0.6B-Khmer
        |
        v
LoRA Fine-Tuning
        |
        v
Model Evaluation
(CER / WER / RTF)
        |
        v
Error Analysis & Improvement
```

## Limitations

Although fine-tuning substantially improved transcription accuracy, several challenges remain:

- English loanwords written in Latin script continue to cause transcription errors.
- Longer voice messages generally produce higher CER.
- The dataset is concentrated in a limited number of e-commerce categories.
- Clip-level splitting may allow recordings from the same speaker or shop to appear across different splits.
- The fine-tuned model achieved an RTF of 1.40 with an unmerged LoRA adapter under four-beam decoding, meaning inference was slower than real time in the evaluated configuration.

The current results should therefore be considered an experimental benchmark rather than a production-ready deployment.

## Future Work

- Expand the dataset with more speakers, shops, dialects, and e-commerce categories.
- Improve the English-to-Khmer transliteration lexicon.
- Apply shop- and speaker-aware dataset splitting.
- Explore LoRA adaptation on both attention and feed-forward layers.
- Investigate adapter merging and INT8/INT4 quantization.
- Optimize decoding for faster and potentially real-time transcription.
- Conduct multi-seed experiments and stronger annotation quality audits.



