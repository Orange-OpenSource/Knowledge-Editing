# ke-utils

A collection of utility functions and core abstractions for other packages (e.g., wikidata-tools, lm-tools, etc.).

## Features

- **Beam Search**: Efficient beam search implementation for language models with KV-cache support
- **Data Processing**: Utilities for lists, arrays, sampling, and transformations
- **MongoDB Integration**: Dump, restore, and client management utilities
- **Download Tools**: Robust file downloading with retry logic
- **General Utilities**: Date validation, JSON/pickle I/O, dynamic imports, and more



## Core Modules

### 1. `general` - General Utilities

A comprehensive collection of utility functions for common tasks.

#### MongoDB Utilities

```python
from ke_utils.general import (
    get_mongodb_client,
    mongodb_dump,
    mongodb_restore,
)

# Get cached MongoDB client
client = get_mongodb_client("mongodb://localhost/mydb")

# Dump collections
mongodb_dump(["collection1", "collection2"], client, "mydb", "/backup")

# Restore collections
mongodb_restore("/backup", client, "mydb", "collection1")
```

**MongoDB Functions:**
- `get_mongodb_client(url)`: Get or create cached client
- `mongodb_dump(collections, conn, db_name, path)`: Dump to BSON
- `mongodb_restore(path, conn, db_name, coll_name)`: Restore from BSON
- `mongodb_exists(path, coll_name)`: Check if dump exists

#### File I/O

```python
from ke_utils.general import dump_json, load_json, load_many_pickle, dump_one_pickle

# JSON
dump_json("file.json", {"key": "value"})
data = load_json("file.json")

# JSONL
dump_json("file.jsonl", [{"a": 1}, {"b": 2}])
lines = load_json("file.jsonl")

# Pickle (append mode)
dump_one_pickle("data.pkl", obj)  # Append to file
objects = load_many_pickle("data.pkl")  # Load all

# Text lists
from ke_utils.general import read_list, save_list
lines = read_list("file.txt")
save_list(["line1", "line2"], "output.txt")
```

#### Data Structures

```python
from ke_utils.general import dotdict

# Dictionary with dot notation
d = dotdict({"key": "value"})
d.key  # "value"
d.new_key = "new"  # Works like regular dict
```

#### Dynamic Import

```python
from ke_utils.general import get_class

# Import class by module path
cls = get_class("os.path")
```

#### List Utilities

```python
from ke_utils.general import uniquifier, concat, select_index, flatten

# Remove duplicates while preserving order
unique = uniquifier([1, 2, 2, 3, 1])  # [1, 2, 3]

# Concatenate lists/arrays/tensors
result = concat([[1, 2], [3, 4]])  # [1, 2, 3, 4]
result = concat([np.array([1]), np.array([2])])  # np.array([1, 2])

# Select by index
selected = select_index([10, 20, 30], [0, 2])  # [10, 30]

# Flatten nested lists
flat = flatten([[1, 2], [3, [4, 5]]])  # [1, 2, 3, 4, 5]
```

#### Sampling

```python
from ke_utils.general import sample_from_list_of_collections, rep_sample

# Efficient sampling from multiple collections
samples = sample_from_list_of_collections([range(100), range(50)], k=10)

# Representative sampling (DataFrame)
import pandas as pd
df_sampled = rep_sample(df, col="category", n=100)
```

#### Download Utilities

```python
from ke_utils.general import download_and_unzip, DownloadError

try:
    download_and_unzip(
        "https://example.com/data.zip",
        extract_to="/data",
        retries=3
    )
except DownloadError as e:
    print(f"Download failed: {e}")
```

#### Timing

```python
from ke_utils.general import TimeItContextManager

with TimeItContextManager("My operation"):
    # Do something
    pass
# Prints: "My operation : 1.234 sec"
```

#### Decorators

```python
from ke_utils.general import singleton, singleton_by_args

@singleton
class MySingleton:
    pass

@singleton_by_args
class MyCache:
    def __init__(self, param):
        self.param = param

# Same args = same instance
a = MyCache(1)
b = MyCache(1)
assert a is b
```

#### Array Utilities

```python
from ke_utils.general import topk_with_indices, logsumexp_by_group

# Top-k with indices
values, indices = topk_with_indices(arr, k=5)

# LogSumExp by group (PyTorch)
result = logsumexp_by_group(x, group_counts)
```

#### Statistical Utilities

```python
from ke_utils.general import pearson_r, confidence_interval_prec

# Pearson correlation (handles NaN/Inf)
r, p_value = pearson_r(x, y)

# Confidence interval formatting
formatter = confidence_interval_prec(prec=2)
# Use with pandas DataFrame.apply()
```

#### Token Search

```python
from ke_utils.general import search_str_in_tokens

# Search for text spans in tokenized text
spans = search_str_in_tokens(
    text="Paris",
    tokens=["The ", "capital ", "is ", "Paris"],
    ignore_case=False
)
# Returns [(start_idx, end_idx), ...]
```

#### Utilities

```python
from ke_utils.general import (
    inf_gen,
    is_subseq,
    create_switch_contextmanager,
    func2dict,
    shuffle_in_unison,
)

# Infinite generator
gen = inf_gen(None)  # Yields None forever

# Subsequence check
is_subseq([1, 2], [0, 1, 2, 3])  # True

# Convert function to dict-like interface
d = func2dict(lambda x: x * 2)
d[5]  # 10

# Shuffle multiple lists together
list1, list2 = shuffle_in_unison([1, 2, 3], ['a', 'b', 'c'], seed=42)
```

#### OpenAI Integration

```python
from ke_utils.general import get_chatgpt_response

# Requires OPENAI_API_KEY environment variable
response = get_chatgpt_response(
    "What is the capital of France?",
    model="gpt-35-turbo-16k-0613",
    temperature=0
)
```

---

### 2. `beamsearch` - Beam Search for Language Models

Efficient beam search implementation with token limiting and KV-cache support.

#### Token Limiters

Control which tokens are allowed during generation.

```python
from ke_utils.beamsearch import (
    TokenLimiter,
    MultiChoicesLimiter,
    DoesNothingLimiter,
    ListTokensLimiter,
)

# Limit to specific token sequences
choices = [[1, 2, 3], [1, 4, 5]]  # Two possible sequences
limiter = MultiChoicesLimiter(choices, eos_token_id=0)

# Allow any token
limiter = DoesNothingLimiter()

# Allow specific tokens
limiter = ListTokensLimiter([10, 20, 30])
```

**TokenLimiter Interface:**
- `step(token)`: Update state with generated token
- `authorized_tokens()`: Get allowed next tokens
- `copy()`: Create stateful copy
- `is_at_initial_state()`: Check if at start
- `finished`: Property indicating completion

#### Beam Search

```python
from ke_utils.beamsearch import beam_search
import torch

# Prepare input
input_ids = torch.tensor([[101, 2023, 2003]])  # Shape: (1, seq_len)

# Run beam search
sequences, scores = beam_search(
    hf_model=model,
    input_ids=input_ids,
    beam_width=5,
    max_new_tokens=20,
    eos_token_id=102,
    score_fn="logprob",  # or "perplexity"
    token_limiter=limiter,  # Optional
    batch_size=32
)

# sequences: (beam_width, new_tokens)
# scores: (beam_width,) - sorted by best score
```

**Parameters:**
- `hf_model`: HuggingFace model (or compatible)
- `input_ids`: Input tensor (1, seq_len)
- `beam_width`: Number of beams
- `max_new_tokens`: Maximum tokens to generate
- `eos_token_id`: End-of-sequence token
- `score_fn`: "logprob" or "perplexity"
- `token_limiter`: Optional token constraint
- `batch_size`: Batch size for inference

**Features:**
- KV-cache support for efficiency
- Token limiting for constrained generation

---

## Configuration

### Environment Variables

```bash
# Storage folder for JSONable/Blueprint objects
export STORAGE_FOLDER="/path/to/storage"

# MongoDB connection URL
export MONGO_URL="mongodb://localhost:27017/mydb"

# Azure OpenAI (for ChatGPT utilities)
export OPENAI_API_KEY="your-key"
```

**Note:** This is a utility package and might be merged with relevant packages in future versions.
