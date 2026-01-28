# wikifactdiff

A Python library for identifying factual changes between two Wikidata snapshots. This package enables tracking knowledge evolution and creating datasets for knowledge editing evaluation. More information in our [paper](https://github.com/Orange-OpenSource/WikiFactDiff).

**IMPORTANT**: This package still needs some debugging because the generated WikiFactDiff contains some errors (invalid factual changes). 

## Features

- **Fact Difference Computation**: Identify NEW, OBSOLETE, and STATIC facts between Wikidata snapshots
- **HuggingFace Dataset Export**: Create evaluation datasets compatible with the HuggingFace ecosystem
- **Temporal Knowledge**: Track how facts change over time
- **Knowledge Editing Support**: Generate comprehensive evaluation datasets

## Quick Start

### Finding Fact Differences

```python
from wikidata_tools.wikidata import TempWikidata, WikidataPrepStage
from wikifactdiff.diff import WikiFactDiff
from know_edit.core import Action

# Load two Wikidata snapshots (must exist before hand, or )
wd_old = TempWikidata("20210104", WikidataPrepStage.PREPROCESSED)
wd_new = TempWikidata("20230227", WikidataPrepStage.PREPROCESSED)

# Create WikiFactDiff
wfd = WikiFactDiff(wd_old, wd_new)

# Build if not already built
wfd.build_and_load()

# Iterate through updates
for update in wfd.iter_updates(clean=True):
    subject = update.triples[0].subject
    relation = update.triples[0].relation

    print(f"({subject.label}, {relation.label}, ...)")
    for triple, action in update:
        print(f"  {action.name}: {triple.object.label}")
```

## Core Concepts

### Actions

WikiFactDiff identifies three types of changes:

| Action | Meaning | Example |
|--------|---------|---------|
| **NEW** | Fact became valid in new snapshot | Biden became president |
| **OBSOLETE** | Fact no longer valid in new snapshot | Trump no longer president |
| **STATIC** | Fact remained valid in both snapshots | Washington is the capital |

### Updates

An **update** groups all changes for a (subject, relation) pair:

```python
# Example: US presidency changed
Update:
  Subject: United States
  Relation: head of government
  Triples:
    OBSOLETE: Donald Trump
    NEW: Joe Biden
```

## WikiFactDiff Class

### Querying

#### By Subject

```python
from wikidata_tools.core import Entity, TripleQuery

usa = Entity("Q30")  # United States
changes = list(wfd.find(TripleQuery(subject=usa)))

for triple, action in changes:
    print(f"{action.name}: {triple.relation.label} → {triple.object.label}")
```

#### By Relation

```python
head_of_gov = Relation("P6")  # head of government
changes = list(wfd.find(TripleQuery(relation=head_of_gov)))
```

#### By Both

```python
query = TripleQuery(subject=usa, relation=head_of_gov)
changes = list(wfd.find(query))
```

### Iterating

```python
# Iterate all updates
for update in wfd.iter_updates(clean=True, show_progress=True):
    # Process update
    pass

# Total number of updates
total = len(wfd)
```

### Checking Entity Status

```python
# Check if entities are physically new (didn't exist in old Wikidata)
entities = [Entity("Q1"), Entity("Q2"), ...]
is_new = list(wfd.is_ph_new(entities))

for entity, new in zip(entities, is_new):
    print(f"{entity.label}: {'NEW' if new else 'Existed'}")
```

## HuggingFace Dataset Export

Create evaluation datasets compatible with HuggingFace. A quick example:

```python
from wikifactdiff.huggingface_utils import save_to_huggingface_parquet
from ke_utils.globals import STORAGE_FOLDER
import os.path as osp

# Define output path
output_folder = osp.join(STORAGE_FOLDER, "wikifactdiff_datasets")

# Export
save_to_huggingface_parquet(wfd, output_folder)
```

**Requirements**:
- `WikidataPopularity` must be built on `wd_new`
- `NeighborFactFinder` must be built (through `NeighborFactFinder(wd_old, wd_new).build`)
- Takes significant time (processes all updates)


## API Reference

### WikiFactDiff

| Method | Description |
|--------|-------------|
| `__init__(wd_old, wd_new)` | Create WikiFactDiff instance |
| `_build()` | Build the difference (run once) |
| `built()` | Check if already built |
| `iter_updates(clean, show_progress)` | Iterate through all updates |
| `find(query)` | Query specific facts |
| `is_ph_new(entities)` | Check if entities are physically new |
| `__len__()` | Get total number of updates |

### NeighborFactFinder

| Method | Description |
|--------|-------------|
| `__init__(kb_old, kb_new)` | Create neighbor finder |
| `_build()` | Build similarity indices |
| `built()` | Check if built |
| `find(triple, n, banned_ent)` | Find n neighbor facts |

### Update Object

| Attribute | Type | Description |
|-----------|------|-------------|
| `triples` | list[TimedTriple] | List of triples |
| `actions` | list[Action] | Corresponding actions |


