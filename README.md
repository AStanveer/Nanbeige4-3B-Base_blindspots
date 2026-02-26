# Nanbeige4-3B-Base_blindspots---
language:
- en
- ms
- zh
license: mit
tags:
- llm-evaluation
- blind-spots
- nanbeige
- reasoning
- multilingual
- adversarial
datasets:
- Nanbeige/Nanbeige4-3B-Base
---
# Evaluation of Nanbeige4-3B-Base: Blind Spot Analysis

**Dataset:** ([Mimi222004/Nanbeige4-3B-Base_blindspots](https://huggingface.co/datasets/Mimi222004/Nanbeige4-3B-Base_blindspots))

## Model Evaluated

- **Model name:** [Nanbeige4-3B-Base](https://huggingface.co/Nanbeige/Nanbeige4-3B-Base)
- **Parameters:** 3B
- **Type:** Base causal language model

This is a base model, not instruction tuned. I selected a base model to observe raw reasoning behavior without alignment layers.

## Dataset

- **Evaluation dataset:** 25 manually constructed prompts
- **Correct:** 16
- **Partial:** 1
- **Incorrect:** 8
- **Accuracy:** 64%

The dataset contains diverse reasoning probes across:
- arithmetic reasoning
- logical negation
- constraint filtering
- multi-step state tracking
- parallel process reasoning
- bilingual prompts
- regional cultural knowledge

All raw outputs are preserved in the attached CSV, including the hallucinated biomedical response described below.

## Environment and Setup

All experiments were conducted in Google Colab using Hugging Face Transformers.

```python
!pip install -U transformers torch datasets huggingface_hub
from transformers import AutoTokenizer, AutoModelForCausalLM
model_name = "Nanbeige/Nanbeige4-3B-Base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
def ask_model(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.0,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

Generation was deterministic with temperature set to 0. Each output was manually labeled as correct, partial, or incorrect.

---

## Core Behavioral Findings

### 1. Negation Logic Failure

The model struggles with nested negation.

**Example:** "I do not not not like eggs."

The output misinterprets triple negation. This indicates weak operator tracking and shallow logical parsing.


### 2. Constraint Filtering Weakness

In counting problems with distractors, the model fails to strictly enforce constraints.

**Example scenario:** monkeys jumping on a bed, chickens on the floor. The question requires counting legs touching the ground. The model incorrectly includes monkeys.

This reflects failure in constraint isolation rather than arithmetic weakness.


### 3. Parallel Process Confusion

When asked how long it takes to dry 30 shirts if 5 shirts take 5 hours, the model partially misunderstood simultaneity.

It treated the process as sequential rather than parallel. This indicates weak reasoning about concurrency.


### 4. Multi-Step State Tracking Degradation

Performance decreases when problems require more than three sequential state updates.

Arithmetic word problems involving layered transformations often produce drift in intermediate states.


### 5. Cross-Language Instability

The model exhibits inconsistent behavior across semantically equivalent prompts in different languages.

In one instance, a simple English subtraction question triggered a hallucinated biomedical response discussing breast cancer. The prompt required only a numerical answer.

A structurally similar subtraction question phrased in Malay was answered correctly.

The full hallucinated biomedical output is included in the dataset CSV.

This suggests instability in internal activation routing across languages. The issue is not missing knowledge. It is inconsistent reasoning behavior triggered by surface language variation.


### 6. Regional Knowledge Blending

For the prompt: "Malaysia merdeka pada tahun?"

The model answered: "16 Agustus 1957."

The correct answer is 31 August 1957. "Agustus" reflects Indonesian spelling. 16 August relates to Indonesian independence events.

This suggests blending between Malaysian and Indonesian historical signals rather than precise regional distinction.


### 7. Visible Reasoning and Overthinking

The model frequently exposes `<think>` traces in its outputs.

It often produces extended reasoning chains for trivial tasks. In several simple arithmetic cases, unnecessary step-by-step reasoning preceded incorrect answers.

This indicates poor regulation of reasoning depth. The model applies verbose internal reasoning even when minimal computation is required.

Over-expansion sometimes increases error probability.


## Interpretation

The model performs well on:
- general factual recall
- surface-level arithmetic
- common-sense queries
- straightforward bilingual prompts

However, it demonstrates systematic weaknesses in:
- nested logical operators
- constraint enforcement
- distractor filtering
- multi-step symbolic tracking
- concurrency reasoning
- cross-language consistency
- regional cultural separation
- reasoning depth calibration

These errors are patterned, not random.


## Proposed Fine-Tuning Directions

Based on observed blind spots, targeted supervised fine-tuning could include:

1. **Multi-step arithmetic datasets** - Problems requiring 4 to 8 sequential updates.
2. **Formal logic datasets** - Nested negation, quantifiers, and validity tasks.
3. **Constraint filtering tasks** - Prompts with explicit distractors that must be ignored.
4. **Parallel process reasoning tasks** - Simultaneous vs sequential reasoning templates.
5. **Multilingual alignment datasets** - English, Malay, and Chinese prompt triplets with identical semantics.
6. **Regional distinction datasets** - Explicitly labeled Malaysian vs Indonesian historical examples.
7. **Reasoning depth calibration tasks** - Reward concise reasoning for simple tasks and penalize unnecessary expansion.


## Estimated Dataset Scale

For meaningful improvement on a 3B base model:
- 20,000 to 50,000 structured reasoning samples
- 5,000 to 10,000 multilingual alignment pairs
- 5,000 region-specific distinction examples
- Additional depth calibration samples

Smaller datasets may reduce isolated errors but are unlikely to improve robustness across all identified failure types.


## Final Assessment

Nanbeige4-3B-Base demonstrates strong fluency and general knowledge recall. However, it shows consistent weaknesses in structured reasoning, constraint tracking, multilingual stability, and regional specificity.

The exposure of internal reasoning traces and its tendency to overthink simple tasks further indicate limited reasoning regulation.

The most significant insight from this evaluation is cross-language instability. Equivalent reasoning tasks do not consistently produce equivalent outputs across languages. Multilingual base model evaluation should therefore include cross-language consistency testing, not single-language benchmarking alone.

The model is capable but not robust. Its failure modes are structured and reproducible, making it a suitable candidate for targeted fine-tuning.
