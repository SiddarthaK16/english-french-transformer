# FR → EN | Transformer from Scratch

**22.5 million sentence pairs. One Transformer. Built from first principles.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-Data_Engineering-CD792C?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In_Development-blue?style=for-the-badge)

---

## Overview

An end-to-end neural machine translation system designed to translate French into English using an encoder-decoder Transformer implemented from scratch in TensorFlow.

Inspired by the seminal paper *Attention Is All You Need*, this project explores the mathematical foundations, architectural decisions, and engineering challenges behind modern language models.

Rather than relying on pretrained translation models, the project aims to implement the core Transformer components independently — from scaled dot-product attention to autoregressive decoding.

The objective is not merely to translate sentences, but to understand the machinery that makes translation possible.

## Dataset

The model uses the large-scale English–French parallel corpus available on Kaggle.

| Property | Description |
|---|---|
| Total sentence pairs | 22,520,376 |
| Source language | French |
| Target language | English |
| Missing values | 0 |
| Original format | CSV |
| Processing format | Apache Parquet |
| Compression | Zstandard |
| Data processing engine | Polars |

**Dataset:** [English–French Translation Corpus](https://www.kaggle.com/datasets/dhruvildave/en-fr-translation-dataset)

The corpus is processed using lazy execution and memory-efficient data pipelines to accommodate large-scale preprocessing on consumer hardware.

## System Architecture

```mermaid
flowchart TD
    A[Raw Parallel Corpus] --> B[Polars Lazy Processing]
    B --> C[Apache Parquet]
    C --> D[Exploratory Data Analysis]
    D --> E[Data Cleaning and Filtering]
    E --> F[Train / Validation / Test Split]
    F --> G[BPE Tokenization]
    G --> H[TensorFlow Data Pipeline]
    H --> I[Transformer Architecture]
    I --> J[Distributed GPU Training]
    J --> K[Model Checkpoints]
    K --> L[Evaluation]
    L --> M[Translation Engine]
```

## Transformer Architecture

The proposed architecture follows the original encoder-decoder Transformer design.

```mermaid
flowchart TD
    A[French Input] --> B[Token Embedding]
    B --> C[Positional Encoding]
    C --> D[Encoder Stack]

    E[Shifted English Input] --> F[Token Embedding]
    F --> G[Positional Encoding]
    G --> H[Masked Self Attention]

    D --> I[Cross Attention]
    H --> I
    I --> J[Feed Forward Network]
    J --> K[Linear Projection]
    K --> L[Next Token Prediction]
```

### Core Components

- Input embeddings
- Sinusoidal positional encoding
- Scaled dot-product attention
- Multi-head attention
- Padding and causal masks
- Position-wise feed-forward networks
- Residual connections
- Layer normalization
- Encoder-decoder cross-attention
- Autoregressive decoding

### Proposed Model Configuration

| Parameter | Configuration |
|---|---:|
| Embedding dimension | 512 |
| Attention heads | 8 |
| Dimension per head | 64 |
| Encoder layers | 6 |
| Decoder layers | 6 |
| Feed-forward dimension | 2048 |
| Vocabulary size | 32,000 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Tokenization | BPE |
| Training precision | Mixed precision |

Final hyperparameters will be determined through experimentation and computational constraints.

## Repository Structure

```text
french-english-transformer/
│
├── notebooks/
│   ├── 00 - Data Conversion.ipynb
│   ├── 01 - EDA.ipynb
│   ├── 02 - Data Cleaning.ipynb
│   ├── 03 - Tokenization.ipynb
│   ├── 04 - Data Pipeline.ipynb
│   ├── 05 - Transformer.ipynb
│   ├── 06 - Model Training.ipynb
│   └── 07 - Evaluation.ipynb
│
├── src/                  # Reusable model implementations
├── configs/              # Model and training configurations
├── tests/                # Component-level tests
│
├── data/
│   └── raw/              # Original dataset
│
├── outputs/
│   ├── data/             # Generated Parquet files
│   ├── tokenizers/       # Vocabulary and tokenizer artifacts
│   ├── models/           # Trained models
│   ├── checkpoints/      # Recoverable training states
│   ├── logs/             # Training logs
│   └── figures/          # EDA and evaluation visualizations
│
├── pyproject.toml
├── uv.lock
├── requirements.txt
├── .gitignore
└── README.md
```

The repository structure will evolve as individual components are implemented.

Large datasets, generated artifacts, and model weights are excluded from Git version control.

## Engineering Approach

This project separates development, data processing, and computationally expensive training.

| Environment | Responsibility |
|---|---|
| Local development | Implementation, preprocessing and debugging |
| Polars | Memory-efficient data engineering |
| GitHub | Source control and reproducibility |
| Kaggle | GPU-accelerated model training |
| TensorFlow | Model implementation and optimization |

The pipeline is designed to support reusable intermediate artifacts, resumable training, and reproducible experiments.

## Getting Started

### Prerequisites

- Python 3.11
- UV package manager
- Sufficient storage for the translation corpus
- GPU access for full-scale training

### Environment Setup

```bash
uv venv --python 3.11

source .venv/bin/activate

uv pip install -r requirements.txt
```

Alternatively, reproduce the locked project environment:

```bash
uv sync
```

### Dataset Setup

Download the original corpus from Kaggle and place the extracted CSV inside:

```text
data/raw/en-fr.csv
```

Execute the notebooks sequentially, beginning with:

```text
00 - Data Conversion.ipynb
```

The conversion notebook generates a compressed Parquet artifact consumed by subsequent stages.

## Development Roadmap

- [x] Project initialization
- [x] Reproducible development environment
- [x] Large-scale dataset acquisition
- [x] CSV to Parquet conversion
- [ ] Exploratory data analysis
- [ ] Corpus cleaning and quality filtering
- [ ] BPE tokenizer training
- [ ] TensorFlow data pipeline
- [ ] Positional encoding
- [ ] Scaled dot-product attention
- [ ] Multi-head attention
- [ ] Transformer encoder
- [ ] Transformer decoder
- [ ] End-to-end architecture
- [ ] Distributed GPU training
- [ ] Beam search decoding
- [ ] Model evaluation
- [ ] Translation API
- [ ] Interactive demonstration

## Evaluation

The trained model will be evaluated using:

- SacreBLEU
- Character F-score (chrF)
- Validation loss
- Token-level accuracy
- Translation inference latency
- Qualitative translation analysis

Results, training curves, and translation examples will be published following model training.

## References

- Vaswani et al. — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [TensorFlow](https://www.tensorflow.org/)
- [Polars](https://docs.pola.rs/)
- [SentencePiece](https://github.com/google/sentencepiece)
- [Apache Parquet](https://parquet.apache.org/)

---

**Built to understand. Engineered to scale.**

*From raw text to attention — one tensor at a time.*