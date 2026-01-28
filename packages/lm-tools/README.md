# lm-tools

A Python library providing convenient wrappers around HuggingFace transformers for working with generative language models. Includes batched inference, credibility functions, prompted models, and token utilities.

## 🌟 Features

- **LanguageModel Wrapper**: Convenient interface for HuggingFace generative language models
- **Batched Inference**: Efficient batch processing with automatic streaming support
- **Credibility Functions**: Evaluate model confidence (e.g. log-probability, perplexity)
- **Prompted Models**: Add prompts/prefixes to any language model (e.g., for few-shot learning)
- **Token Utilities**: Helper functions for working with tokenizers and spans
- **Random Baseline**: RandomLM for testing and baseline comparisons

**Disclaimer:** This library was not designed to be used in conjunction to LLM training.

## 🚀 Quick Start

### Basic Language Model Usage

```python
import torch
from lm_tools.core import LanguageModel

# Load a language model
lm = LanguageModel.from_pretrained_name(
    "gpt2",
    device_map="auto",
    torch_dtype=torch.bfloat16
)

# Process text
texts = ["Hello, world!", "How are you?"]
with torch.no_grad():
    output = lm.batch_forward_text(texts, batch_size=2)

print(f"Output shape: {output.logits.shape}")
```

### Using Credibility Functions

```python
from lm_tools.core import LogProbability, NegPerplexity

# Evaluate model confidence
logprob = LogProbability()

texts = [
    "The capital of France is Paris.",
    "The capital of France is London.",
]

with torch.no_grad():
    scores = lm.credibility_text(texts, logprob)

for text, score in zip(texts, scores):
    print(f"{score:8.2f} | {text}")
```

### Prompted Language Models

```python
from lm_tools.core import PromptedLanguageModel

# Add a prompt to guide the model
prompt = "You are a helpful AI assistant. "

prompted_lm = PromptedLanguageModel(
    lm=lm,
    prompt=prompt
)

# The prompt is automatically prepended to all inputs
with torch.no_grad():
    output = prompted_lm.batch_forward_text(["Hello!"])
```

## 📚 Documentation

### Core Classes

#### `LanguageModel`

A wrapper around HuggingFace transformers for generative language models.

**Loading Methods:**

```python
# Method 1: Load by name (easiest)
lm = LanguageModel.from_pretrained_name(
    "gpt2",
    device_map="auto",
    torch_dtype=torch.bfloat16
)

# Method 2: Load with separate configs
lm_config = {
    "pretrained_model_name_or_path": "gpt2",
    "device_map": "auto",
    "torch_dtype": torch.bfloat16,
}
tok_config = {
    "pretrained_model_name_or_path": "gpt2",
}
lm = LanguageModel.from_pretrained(lm_config, tok_config)

# Method 3: Use HuggingFace objects directly
from transformers import AutoTokenizer, AutoModelForCausalLM

hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")
hf_model = AutoModelForCausalLM.from_pretrained("gpt2", device_map="auto")
lm = LanguageModel(hf_model, hf_tokenizer)
```

**Key Methods:**

| Method | Description |
|--------|-------------|
| `tokenize(texts)` | Tokenize texts with padding and attention mask |
| `forward(**tokens)` | Standard forward pass |
| `batch_forward(**tokens, batch_size)` | Batched forward with automatic chunking |
| `batch_forward_text(texts, batch_size)` | Tokenize and process in batches |
| `credibility_text(texts, credibility_fn)` | Evaluate text credibility |

**Properties:**

```python
lm.lm_name          # Model name
lm.tok_name         # Tokenizer name
lm.device           # Device (cuda/cpu)
lm.precision        # Model precision (float16, float32, etc.)
lm.hf_model         # Underlying HuggingFace model
lm.hf_tokenizer     # Underlying HuggingFace tokenizer
```

#### `CredibilityFunction`

Base class for functions that measure how "credible" or "confident" a model finds text.

**Built-in Credibility Functions:**

**1. LogProbability**

Sum of log probabilities of all tokens.

```python
from lm_tools.core import LogProbability

logprob = LogProbability()

# Evaluate full text
scores = lm.credibility_text(texts, logprob)

# Evaluate specific spans only
compute_on = ["Paris", "London"]  # Only evaluate these parts
scores = lm.credibility_text(texts, logprob, compute_on=compute_on)
```

**2. NegPerplexity**

Negative perplexity (normalized measure, higher is better).

```python
from lm_tools.core import NegPerplexity

negperp = NegPerplexity()
scores = lm.credibility_text(texts, negperp)
```

#### `PromptedLanguageModel`

Wraps a language model to automatically prepend a prompt to all inputs.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `lm` | LanguageModel | Base language model to wrap |
| `prompt` | str | Prompt text to prepend |
| `retokenize` | bool | If True, decode input and re-tokenize with prompt. If False (default), concatenate tokens |
| `truncate_prompt` | bool | If True, exclude prompt from output logits |

**Usage:**

```python
from lm_tools.core import PromptedLanguageModel

# Create prompted model
prompted_lm = PromptedLanguageModel(
    lm=base_lm,
    prompt="Translate to French: ",
    retokenize=False,
    truncate_prompt=True
)

# Change prompt dynamically
prompted_lm.prompt = "You are a scientist. "

# Use like a regular LanguageModel
output = prompted_lm.batch_forward_text(["Hello world"])
```

**Modes:**

- **`retokenize=False`** (default, faster): Tokenize prompt and input separately, concatenate tokens
- **`retokenize=True`** (more accurate for some cases): Decode input text, prepend prompt string, re-tokenize everything

**Use Cases:**

- Few-shot learning with examples
- Instruction following
- Context setting
- Role-playing personas
- Chain-of-thought prompting

#### `RandomLM`

A baseline language model that assigns uniform random probabilities to all tokens.

```python
# Create random baseline
random_lm = LanguageModel.from_pretrained_name("random")

# Use for comparison
with torch.no_grad():
    real_scores = lm.credibility_text(texts, logprob)
    random_scores = random_lm.credibility_text(texts, logprob)
```

Useful for:
- Testing pipelines
- Baseline comparisons
- Sanity checks

### Streaming Inference

For large batches, use streaming to process and access results incrementally:

```python
texts = [f"Sentence {i}" for i in range(1000)]
tokens = lm.tokenize(texts)

with torch.no_grad():
    for (start, end), output, batch_ids, batch_mask in lm.batch_forward(
        tokens['input_ids'],
        tokens['attention_mask'],
        batch_size=32,
        streaming="all"  # Stream all components
    ):
        print(f"Processed texts {start} to {end-1}")
        # Process output as it becomes available
```

**Streaming Options:**

- `streaming=None`: No streaming (default), returns final output only
- `streaming="output"`: Stream just the output (contains logits)
- `streaming="all"`: Stream output, input_ids, and attention_mask

### Token Utilities

Helper functions for working with tokens and spans:

```python
from lm_tools.utils import get_tokens, get_span_tokens

# Get tokens for a text
text = "Hello, world!"
tokens = get_tokens(text, lm.hf_tokenizer)

# Get tokens for a specific span in text
full_text = "The capital of France is Paris."
span = "Paris"
span_tokens = get_span_tokens(full_text, span, lm.hf_tokenizer)
```


## 🎓 Examples

Comprehensive Jupyter notebook examples are available in the `examples/` directory:

1. **[01_basic_language_models.ipynb](examples/01_basic_language_models.ipynb)**
   - Loading models (3 different methods)
   - Basic inference (single and batched)
   - Streaming inference for large batches
   - Model properties and utilities
   - Tokenizer usage
   - RandomLM baseline

2. **[02_credibility_functions.ipynb](examples/02_credibility_functions.ipynb)**
   - Log-probability evaluation
   - Span-based credibility (evaluate specific parts of sentences)
   - Batched credibility computation
   - Ranking completions by credibility
   - Creating custom credibility functions

3. **[03_prompted_lm.ipynb](examples/03_prompted_lm.ipynb)**
   - Basic prompted models
   - Few-shot learning with examples
   - Comparing prompted vs unprompted
   - Retokenization modes
   - Instruction-following examples

## 🎯 Use Cases

### Fact-Checking

```python
# Compare factual vs non-factual statements
logprob = LogProbability()

facts = [
    "Water boils at 100 degrees Celsius.",
    "Water boils at 50 degrees Celsius.",
]

scores = lm.credibility_text(facts, logprob)
# Higher score = more credible to the model
```

### Few-Shot Learning

```python
# Add examples as a prompt
few_shot_prompt = """
Review: Amazing movie!
Sentiment: Positive

Review: Terrible film.
Sentiment: Negative

Review: """

prompted_lm = PromptedLanguageModel(lm, few_shot_prompt)
output = prompted_lm.batch_forward_text(["It was okay."])
```

### Model Comparison

```python
# Compare different models
models = [
    LanguageModel.from_pretrained_name("gpt2"),
    LanguageModel.from_pretrained_name("distilgpt2"),
]

test_text = "The capital of France is"

for model in models:
    output = model.batch_forward_text([test_text])
    next_token_id = output.logits[0, -1].argmax()
    next_token = model.hf_tokenizer.decode(next_token_id)
    print(f"{model.lm_name}: '{next_token}'")
```

## 🔧 Advanced Configuration

### Device Management

```python
# Automatic device placement
lm = LanguageModel.from_pretrained_name("gpt2", device_map="auto")

# Manual device placement
lm = LanguageModel.from_pretrained_name("gpt2", device_map={"": "cuda:0"})

# CPU only
lm = LanguageModel.from_pretrained_name("gpt2", device_map={"": "cpu"})
```

### Precision Control

```python
# Half precision (faster, less memory)
lm = LanguageModel.from_pretrained_name("gpt2", torch_dtype=torch.bfloat16)

# Full precision
lm = LanguageModel.from_pretrained_name("gpt2", torch_dtype=torch.float32)

# 8-bit quantization (WARNING: lm.precision will not behave correctly in this case)
lm_kwargs = {
            'pretrained_model_name_or_path' : 'gpt2',
            "device_map" : 'cuda',
            'load_in_8bit': True
}
tok_kwargs = {
            "pretrained_model_name_or_path" : 'gpt2'
}
lm = LanguageModel.from_pretrained(lm_kwargs, tok_kwargs)
```