# know-edit

A Python library for editing factual knowledge in language models. This package implements state-of-the-art knowledge editing algorithms including ROME, MEMIT, MEND, and fine-tuning approaches.

## Features

- **EasyEdit Integration**: enables the access to many algorithms from [EasyEdit](https://github.com/zjunlp/EasyEdit): AlphaEdit, GRACE, ROME, FT, LoRA, MEMIT
- **Prompt-based Editing**: In-context knowledge injection through PROMPT algorithm
- **Single and Batch Editing**: Edit one fact or multiple facts simultaneously
- **Reversible Edits**: Store and revert model changes
- **WikiFactDiff Integration**: Apply temporal knowledge updates from Wikidata

## Quick Start

### Basic Single Fact Editing

```python
from wikidata_tools.core import Entity, Relation, Triple
from wikidata_tools.wikidata import TempWikidata, WikidataPrepStage
from verb_tools.core import WikiFactDiffVerbalizer
from know_edit.core import Edit, Action
from know_edit.easyedit_algo import EasyEditAlgorithm

# Load knowledge base and verbalizer
kb = TempWikidata("20230101", WikidataPrepStage.PREPROCESSED)
verb = WikiFactDiffVerbalizer()

# Create edit: Change capital of France from Paris to Lyon
france = Entity("Q142", "France")
paris = Entity("Q90", "Paris")
lyon = Entity("Q456", "Lyon")
capital_rel = Relation("P36")

edit = Edit(
    triples=[
        Triple(france, capital_rel, paris),
        Triple(france, capital_rel, lyon)
    ],
    actions=[Action.OBSOLETE, Action.NEW]
)

# Initialize ROME algorithm via EasyEdit
rome = EasyEditAlgorithm(
    algorithm_name="ROME",
    hparams_filename="gpt2-xl.yaml",
    verb=verb
)

# Apply edit
delta = rome.edit(edit, return_copy=True)

# Test the edit
# ... (use know-measure package to evaluate)

# Revert if needed
rome.reset()
```


### WikiFactDiff Integration

```python
from wikifactdiff.diff import WikiFactDiff

# Load temporal snapshots
kb_old = TempWikidata("20210104", WikidataPrepStage.PREPROCESSED)
kb_new = TempWikidata("20230227", WikidataPrepStage.PREPROCESSED)

# Get temporal updates
wfd = WikiFactDiff(kb_old, kb_new)
if not wfd.built():
    wfd._build()

# Find replacement updates
replacement_updates = []
for update in wfd.iter_updates(clean=True):
    actions = [a for _, a in update]
    if Action.OBSOLETE in actions and Action.NEW in actions:
        replacement_updates.append(update)
    if len(replacement_updates) >= 10:
        break

# Convert to Edit
triples = []
actions = []
for update in replacement_updates:
    for triple, action in update:
        triples.append(triple)
        actions.append(action)

temporal_edit = Edit(triples=triples, actions=actions)

# Initialize MEMIT algorithm for batch editing
memit = EasyEditAlgorithm(
    algorithm_name="MEMIT",
    hparams_filename="gpt2-xl.yaml",
    verb=verb
)

# Apply using MEMIT
delta = memit.edit(temporal_edit, return_copy=True)
```

## Core Concepts

### Actions

Knowledge edits are defined by actions on triples:

| Action | Value | Meaning | Example |
|--------|-------|---------|---------|
| **NEW** | 2 | Fact becomes valid (learn) | Biden becomes president |
| **OBSOLETE** | 0 | Fact no longer valid (forget) | Trump no longer president |
| **STATIC** | 1 | Fact remains valid (keep) | Washington is the capital |

### Edit

An **Edit** groups triples with their corresponding actions:

```python
from know_edit.core import Edit, Action

edit = Edit(
    triples=[triple1, triple2, triple3],
    actions=[Action.OBSOLETE, Action.NEW, Action.STATIC]
)

# Get edit scenario
scenario = edit.get_scenario()  # EditScenario.REPLACE_OBJECT

# Group by subject-relation pairs
groups = edit.to_groups()

# Group by action
by_action = edit.group_by_action()
```

### Editing Algorithms

The package provides several editing algorithms:

```python
from know_edit.core import EditingAlgorithm

class EditingAlgorithm:
    def edit(self, edit: Edit, return_copy: bool = False) -> LanguageModelDelta:
        """Apply edit to the language model."""

    def reset(self) -> None:
        """Reset model to original state."""
```

### Language Model Delta

Stores parameter changes for reverting edits:

```python
from know_edit.core import LanguageModelDelta

# After editing
delta = algorithm.edit(edit, return_copy=True)

# Revert the edit
delta.apply(lm)
```

## Editing Algorithms

### EasyEdit Package

Access knowledge editing algorithms from the [EasyEdit](https://github.com/zjunlp/EasyEdit) framework through the `EasyEditAlgorithm` wrapper class.

**Example of Supported Algorithms**: ROME, MEMIT, FT, LoRA, GRACE, AlphaEdit (RECOMMENDED)

**Usage**:

```python
from know_edit.easyedit_algo import EasyEditAlgorithm
from verb_tools.core import WikiFactDiffVerbalizer

verb = WikiFactDiffVerbalizer()

# Initialize with algorithm name and hyperparameters file
easyedit_alg = EasyEditAlgorithm(
    algorithm_name="ROME",
    hparams_filename="gpt2-xl.yaml",  # Located in EasyEdit's hparams folder
    verb=verb
)

# Apply edit
delta = easyedit_alg.edit(edit, return_copy=True)

# Revert if needed
easyedit_alg.reset()
```

**Notes**:
- Hyperparameter files must exist in `easyedit/hparams/{algorithm_name}/` directory
- Some algorithms support batch editing (MEMIT, ROME, FT, etc.)
- Use `BatchEditor.is_batchable_method(algorithm_name)` to check batch support

### PROMPT (Prompt-based Editing)

Add knowledge through prompts without changing weights.

**When to use**:
- No weight changes allowed
- Temporary knowledge injection
- Testing and prototyping
- Context-based updates

**Characteristics**:
- No weight modification
- Uses prompt engineering
- Easily reversible
- Context window limited

```python
from know_edit.algo import PROMPT, PROMPTHyperParams
from lm_tools.core import PromptedLanguageModel

# Create prompted model
lm_prompted = PromptedLanguageModel.from_pretrained_name(
    "gpt2",
    device_map="auto",
    torch_dtype=torch.bfloat16
)

prompt_hp = PROMPTHyperParams(
    precision=Precision.BFLOAT16,
    prompts_to_include=['present']
)

prompt = PROMPT(lm_prompted, prompt_hp, verb)
delta = prompt.edit(edit, return_copy=True)
```


## API Reference

### Edit Class

| Method | Description |
|--------|-------------|
| `__init__(triples, actions)` | Create edit from triples and actions |
| `get_scenario()` | Determine edit scenario type |
| `to_groups()` | Group triples by (subject, relation) |
| `group_by_action()` | Group triples by action |
| `__iter__()` | Iterate over (triple, action) pairs |

### EasyEditAlgorithm Class

| Method/Parameter | Description |
|------------------|-------------|
| `__init__(algorithm_name, hparams_filename, verb, verb_config, action_to_inject, edit_batch_size)` | Initialize algorithm with EasyEdit backend |
| `algorithm_name` | Name of algorithm: "ROME", "MEMIT", "FT", "LoRA", "GRACE", "AlphaEdit" |
| `hparams_filename` | JSON file in `easyedit/hparams/{algorithm_name}/` directory |
| `verb` | TemplateVerbalizer for converting triples to text |
| `verb_config` | Optional VerbalizeConfig for customizing verbalization |
| `action_to_inject` | Tuple of actions to inject (default: `(Action.NEW,)`) |
| `edit_batch_size` | Batch size for edits (None = all at once) |
| `edit(edit, return_copy)` | Apply edit and optionally return weights delta |
| `reset()` | Restore model to original state |
| `format_edit_in_easyedit_format(edit)` | Convert Edit to EasyEdit format (prompts, targets, subjects) |
| `config_is_possible(algorithm_name, hparams_filename)` | Static method to check if config file exists |

### LanguageModelDelta

| Method | Description |
|--------|-------------|
| `__init__(delta_to_orig)` | Create delta from parameter dict |
| `apply(lm)` | Apply (or revert) delta to model |
