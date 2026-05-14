# NLP Project

# Fine-Tuning vs In-Context Learning (ICL) for Small Language Models

A comparative study of **LoRA fine-tuning vs In-Context Learning (ICL)** on `Flan-T5-small (76M)` across GLUE benchmark tasks.

---

## Objective

To identify the **crossover point** where In-Context Learning (ICL) matches or exceeds LoRA fine-tuning, and analyze how this varies across different NLP task types.

---

## Setup

### Environment
- Python 3.10+
- CUDA GPU (T4 or similar recommended)

### Install Dependencies

```bash
pip install transformers[torch] datasets peft accelerate evaluate \
            scikit-learn matplotlib seaborn pandas numpy scipy
```

---

## Model & Configuration

| Component | Details |
|----------|--------|
| Model | `google/flan-t5-small` |
| Parameters | 76.9M |
| Context Limit | 512 tokens |
| Method | LoRA fine-tuning |
| Trainable Params | ~884K |
| LoRA Rank | r=8, α=16 |

LoRA is applied to Q/K/V/O projections and FFN layers.

---

## Tasks

- SST-2: Sentiment Analysis  
- RTE: Natural Language Inference  
- MRPC: Paraphrase Detection  

---

## Experimental Design

### In-Context Learning (ICL)
```
k ∈ {0, 1, 3, 5, 8, 16, 32}
```

### LoRA Fine-Tuning
```
n ∈ {100, 250, 500, 1000, 2000, 3000}
```

---

## Key Results

### 1. Task Dependency is Critical
Performance crossover depends more on **task type** than dataset size.

---

### 2. SST-2 (Sentiment Analysis)
- 8-shot ICL: **88.4%**
- LoRA (3000 samples): **87.8%**

➡ ICL slightly outperforms LoRA on this task.

---

### 3. RTE & MRPC (Reasoning-heavy Tasks)
- LoRA outperforms ICL from ~250 samples onward
- Gains:
  - RTE: +14.8 pp
  - MRPC: +40.2 pp

---

### 4. Context Length Limitation
- k = 32 → ~582 tokens (exceeds 512 limit)
- Leads to performance collapse:
  - SST-2: 88.4% → 49.1%
  - MRPC: 69.4% → 31.6%

---

### 5. Practical ICL Limit
```
k ≤ 16
```

Beyond this, context overflow negatively impacts performance.

---

## Recommendations

| Use Case | Best Approach |
|----------|--------------|
| Fast prototyping | ICL (k = 8–16) |
| Sentiment classification | ICL |
| NLI / reasoning tasks | LoRA |
| Production systems | LoRA (lower latency, stable performance) |

---

## Key Insights

- ICL performs well on simpler pattern-based tasks
- LoRA is stronger for reasoning-heavy tasks
- Small models are highly sensitive to context length limits

---

## Project Structure

```
NLP-project/
│
├── Notebook/
│   └── FT_ICL_NLP.ipynb
│
├── Research_Report/
│   └── ICL_FT_NLP_Research_Paper.pdf
│
└── README.md
```
