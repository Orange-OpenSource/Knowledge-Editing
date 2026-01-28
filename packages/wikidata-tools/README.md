# wikidata-tools

A comprehensive Python toolkit for working with Wikidata dumps, providing efficient storage, querying, and temporal reasoning capabilities for knowledge graphs.

## Overview

`wikidata-tools` enables you to:

- 📥 **Download and preprocess** Wikidata dumps (50+ GB compressed)
- 💾 **Store in MongoDB** with optimized indexing for fast queries
- 🔍 **Query knowledge** using intuitive Python APIs
- ⏱️ **Temporal reasoning** - query facts valid at specific times
- 🔗 **Entity linking** - find and disambiguate entities by labels/aliases
- 🚀 **In-memory knowledge bases** - fast, lightweight KG for small datasets
- 📊 **Entity popularity** - importance scores based on Wikipedia views

## Installation

```bash
# Install from local package
pip install -e packages/wikidata-tools

# Or add as dependency in pyproject.toml
dependencies = ["wikidata-tools"]
```

### Prerequisites

- **Python**: ≥3.11
- **MongoDB**: Required for full Wikidata dumps
- **Disk Space**: ~100GB for a complete preprocessed dump
- **Memory**: 8GB+ recommended

## Quick Start

### Working with Full Wikidata Dumps (MongoDB)

```python
from wikidata_tools.wikidata import Wikidata, WikidataPrepStage
from wikidata_tools.core import Entity, TripleQuery

# Connect to a Wikidata dump in MongoDB
wd = Wikidata(
    time="20231201",  # YYYYMMDD format
    stage=WikidataPrepStage.PREPROCESSED,
    mongodb_url="mongodb://127.0.0.1"  # Optional, defaults to localhost
)

# Query an entity
einstein = Entity("Q937")
wd.inject_info(einstein)  # Load label and description
print(f"{einstein.label}: {einstein.description}")

# Find facts about Einstein
query = TripleQuery(subject=einstein)
for fact in wd.find(query):
    wd.inject_info(fact)
    print(f"  {fact.relation.label}: {fact.object.label}")

# Search entities by label
results = wd.find_from_label(["Paris", "Albert Einstein"])
for label, entities in results.items():
    for ent in entities:
        print(f"{label} → {ent.id}: {ent.label}")
```

### In-Memory Knowledge Bases

```python
from wikidata_tools.wikidata import InMemoryWikidata
from wikidata_tools.core import Entity, Relation, Triple, TripleQuery

# Create in-memory knowledge base
kb = InMemoryWikidata()

# Add triples
paris = Entity("Q90", label="Paris")
france = Entity("Q142", label="France")
capital_of = Relation("P1376", label="capital of")

kb.add_triples([Triple(paris, capital_of, france)])

# Query
query = TripleQuery(subject=paris)
for triple in kb.find(query):
    print(f"{triple.subject.label} {triple.relation.label} {triple.object.label}")

# Save and load
kb.save("/tmp/my_kb")
kb_loaded = InMemoryWikidata.from_disk("/tmp/my_kb")
```

### Temporal Queries

```python
from wikidata_tools.wikidata import TempWikidata
from wikidata_tools.core import TimedTripleQuery, Date, Entity, Relation

# Connect with temporal support
wd = TempWikidata(time="20231201", stage=WikidataPrepStage.PREPROCESSED)

# Query who was president on a specific date
usa = Entity("Q30")
head_of_gov = Relation("P6")

query = TimedTripleQuery(
    subject=usa,
    relation=head_of_gov,
    valid_at=Date.from_string("2020-06-15")
)

for triple in wd.find(query):
    wd.inject_info(triple.object)
    print(f"{triple.object.label} (valid: {triple.valid_between})")
```

## Core Features

### 1. Data Types

#### Entities and Relations

```python
from wikidata_tools.core import Entity, Relation

# Entities represent things (people, places, concepts)
paris = Entity("Q90", label="Paris", description="capital of France")

# Relations represent properties/predicates
capital_of = Relation("P1376", label="capital of")
```

#### Dates and Temporal Data

```python
from wikidata_tools.core import Date, Interval

# Create dates with different precision levels
day_date = Date.from_string("2024-01-15")      # Day precision
month_date = Date.from_string("2024-01")        # Month precision
year_date = Date.from_string("2024")            # Year precision

# Access components
print(f"Year: {day_date.year}, Month: {day_date.month}, Day: {day_date.day}")

# Intervals
interval = Interval(
    start=Date.from_string("2020-01-01"),
    end=Date.from_string("2023-12-31")
)

# Date operations
date1 = Date.from_string("2024-06-15")
date2 = Date.from_string("2024-01-01")
diff = date1 - date2  # timedelta
midpoint = interval.midpoint()  # Date
```

#### Quantities and Units

```python
from wikidata_tools.core import Quantity, Unit

# Quantities with units
meter = Unit("Q11573", symbol="m", label="meter")
height = Quantity(324, meter)
print(height.label)  # "324 m"

# Dimensionless quantities
population = Quantity(2165423)
```

#### Triples and Facts

```python
from wikidata_tools.core import Triple, TimedTriple, Interval

# Basic triple (subject, relation, object)
triple = Triple(paris, capital_of, france)

# Temporal triple with validity period
timed_triple = TimedTriple(
    subject=paris,
    relation=capital_of,
    object=france,
    valid_between=Interval(Date.from_string("1944"), None)
)
```

### 2. Querying Knowledge

#### Basic Queries

```python
from wikidata_tools.core import TripleQuery

# Query with specific subject
query = TripleQuery(subject=paris)

# Query with specific relation
query = TripleQuery(relation=capital_of)

# Query with specific object
query = TripleQuery(object=france)

# Combined query
query = TripleQuery(subject=paris, relation=capital_of, object=france)

# Multiple subjects/relations/objects
query = TripleQuery(subject=[paris, london, berlin])
```

#### Temporal Queries

```python
from wikidata_tools.core import TimedTripleQuery

# Query at specific date
query = TimedTripleQuery(
    subject=usa,
    relation=head_of_gov,
    valid_at=Date.from_string("2020-01-15")
)

# Query at "present" (Wikidata snapshot time)
query = TimedTripleQuery(
    subject=usa,
    relation=head_of_gov,
    valid_at="present"
)

# Query during an interval
query = TimedTripleQuery(
    subject=usa,
    relation=head_of_gov,
    valid_at=Interval(Date.from_string("2016"), Date.from_string("2020"))
)

# Get all temporal versions (no time filter)
query = TimedTripleQuery(subject=paris, relation=population, valid_at=None)
```

### 3. Entity Linking

```python
# Find entities by label
results = wd.find_from_label(["Paris", "Albert Einstein", "Python"])

for label, entities in results.items():
    print(f"'{label}' matched {len(entities)} entities")
    for ent in entities:
        print(f"  {ent.id}: {ent.label} | {ent.description}")

# Get all names/aliases for entities
entities = [Entity("Q90"), Entity("Q142")]
all_names = wd.get_all_names_of_entity(entities)

for entity, names in zip(entities, all_names):
    print(f"{entity.id}: {names}")  # [main_label, alias1, alias2, ...]
```

### 4. Building Wikidata Dumps

```python
from wikidata_tools.wikidata import Wikidata, WikidataPrepStage

# Discover available dumps
available = Wikidata.available_dumps(refresh=True, verbose=True)
print(f"Available dumps: {available}")

# Build a dump
wd = Wikidata(
    time="20231201",
    stage=WikidataPrepStage.PREPROCESSED,  # or ALMOST_RAW
    mongodb_url="mongodb://127.0.0.1"
)

# Start build (downloads, processes, loads into MongoDB)
# WARNING: Takes hours and requires ~100GB disk space
wd.build()

# Check if already built
if wd.built():
    print("Dump is ready!")
```

#### Preprocessing Stages

- **`ALMOST_RAW`**: Minimal processing, faster build (~2-4 hours)
  - Direct load from JSON dump
  - Good for basic queries and testing

- **`PREPROCESSED`**: Advanced processing, optimized queries (~6-12 hours)
  - Additional indexing and normalization
  - Better for production use
  - Required for some advanced features

### 5. Sampling and Statistics

```python
# Sample random entities
sample = list(wd.sample_subjects(n=100, contains_label=True))

# Sample random relations
relations = list(wd.sample_relations(n=50))

# Get total entity count
total = wd.number_of_subjects()

# Get all relations in dump
all_relations = wd.get_all_relations()

# Get temporal/functional relations
temporal_rels = wd.get_temporal_functional_relations()
```

### 6. Working with Entity Types

```python
# Get types of entities (instance-of, subclass-of)
entities = [Entity("Q937"), Entity("Q90")]  # Einstein, Paris
types = wd.get_all_types_of_entity(entities)

for entity, entity_types in zip(entities, types):
    wd.inject_info(entity)
    print(f"{entity.label} is:")
    for t in entity_types[:5]:
        wd.inject_info(t)
        print(f"  - {t.label}")
```

### 7. Entity Popularity (Optional)

```python
from wikidata_tools.wikidata import WikidataPopularity

# Build popularity data (based on Wikipedia page views)
pop = WikidataPopularity(time="20231201")
pop.build()  # Takes additional time

# Get popularity scores
entities = [Entity("Q90"), Entity("Q84")]  # Paris, London
scores = pop.get_popularity(entities)
print(f"Popularity scores: {scores}")

# Iterate entities by popularity
for entity, score in pop.iterate_subjects(pop_order="descending"):
    print(f"{entity.id}: {score}")
    if score < 0.5:  # Stop at low popularity
        break
```

### 8. Advanced Features

#### Information Injection

```python
# Inject labels and descriptions into entities
entities = [Entity("Q90"), Entity("Q142")]
wd.inject_info(entities)  # Loads from Wikidata

# Inject info for entire triples
for triple in wd.find(query):
    wd.inject_info(triple)  # Injects for subject, relation, object
    print(f"{triple.subject.label} → {triple.object.label}")
```

#### Relation Examples

```python
# Get example usage of a relation
relation = Relation("P19")  # place of birth
example = wd.retrieve_example(relation)

if example:
    wd.inject_info(example)
    print(f"{example.subject.label} --{example.relation.label}--> {example.object.label}")
```

#### Batch Operations

```python
# Query multiple entities efficiently
entities = [Entity("Q90"), Entity("Q84"), Entity("Q64")]
query = TripleQuery(subject=entities)  # Batched internally

# Find from multiple labels at once
labels = ["Paris", "London", "Berlin", "Rome", "Madrid"]
results = wd.find_from_label(labels)  # Single batched query
```

## Examples

The `examples/` folder contains comprehensive demonstrations:

1. **`01_wikidata_mongodb_basics.py`**
   - Connecting to Wikidata in MongoDB
   - Basic queries and entity lookups
   - Searching by labels
   - Getting entity types and aliases

2. **`02_temporal_queries.py`**
   - Point-in-time queries
   - Interval queries
   - Working with "present"
   - Tracking changes over time
   - Date precision handling

3. **`03_entity_linking_pipeline.py`**
   - Building entity linking systems
   - Disambiguation strategies
   - Context-based linking
   - Batch linking operations

4. **`04_building_and_exploring.py`**
   - Discovering available dumps
   - Building dumps from scratch
   - Exploring data structure
   - Statistics and metadata

### Running Examples

```bash
# Make sure MongoDB is running
mongod

# Run an example
python packages/wikidata-tools/examples/01_wikidata_mongodb_basics.py
```

## MongoDB Configuration

### Default Configuration

By default, `wikidata-tools` connects to MongoDB at `mongodb://127.0.0.1`.

### Custom Configuration

```python
# Option 1: Pass URL directly
wd = Wikidata(time="20231201", stage=WikidataPrepStage.PREPROCESSED,
              mongodb_url="mongodb://username:password@host:port")

# Option 2: Use environment variable
import os
os.environ["MONGO_URL"] = "mongodb://username:password@host:port"
wd = Wikidata(time="20231201", stage=WikidataPrepStage.PREPROCESSED)
```

### MongoDB Collections

Wikidata dumps are stored in the `wiki` database with collection names like:
- `wikidata__20231201__PREPROCESSED`
- `wikidata__20231201__ALMOST_RAW`
- `20231201_entities_importance` (popularity data)

## Performance Tips

1. **Batch Queries**: Query multiple entities at once
   ```python
   query = TripleQuery(subject=[ent1, ent2, ent3])  # Faster than 3 separate queries
   ```

2. **Use Appropriate Stage**:
   - `ALMOST_RAW` for simple queries
   - `PREPROCESSED` for complex queries and production

3. **Limit Results**: Use Python slicing for large result sets
   ```python
   facts = list(wd.find(query))[:100]  # First 100 only
   ```

4. **Cache Frequently Used Data**: Store loaded entities to avoid repeated queries

5. **InMemoryWikidata for Small Datasets**: Much faster for datasets < 100K triples

6. **Progress Indicators**: Use `show_progress=True` for long operations
   ```python
   results = wd.find_from_label(labels, show_progress=True)
   ```

## API Reference

### Core Classes

- **`Entity`**: Represents a Wikidata entity (Q-IDs)
- **`Relation`**: Represents a Wikidata property (P-IDs)
- **`Literal`**: Base class for literal values (String, Date, Quantity)
- **`Triple`**: A fact (subject, relation, object)
- **`TimedTriple`**: A fact with temporal validity
- **`TripleQuery`**: Query specification for finding triples
- **`TimedTripleQuery`**: Temporal query specification
- **`Date`**: Date with precision (year/month/day)
- **`Interval`**: Time interval with start and end dates
- **`Quantity`**: Numeric value with optional unit

### Wikidata Classes

- **`Wikidata`**: Interface to full Wikidata dump in MongoDB
- **`TempWikidata`**: Wikidata with full temporal query support
- **`InMemoryWikidata`**: Lightweight in-memory knowledge base
- **`WikidataPopularity`**: Entity importance/popularity scores
- **`WikidataPrepStage`**: Enum for preprocessing stages (ALMOST_RAW, PREPROCESSED)

### Key Methods

#### Wikidata/TempWikidata
- `find(query)`: Find triples matching query
- `inject_info(entities)`: Load labels and descriptions
- `find_from_label(labels)`: Find entities by label/alias
- `get_all_names_of_entity(entities)`: Get all names for entities
- `get_all_types_of_entity(entities)`: Get entity types
- `sample_subjects(n)`: Random sample of entities
- `sample_relations(n)`: Random sample of relations
- `number_of_subjects()`: Total entity count
- `build()`: Download and build the dump
- `built()`: Check if dump exists
- `available_dumps()`: List available dumps

#### InMemoryWikidata
- All Wikidata methods plus:
- `add_triples(triples)`: Add triples to KB
- `add_aliases(aliases)`: Add entity aliases
- `save(path)`: Save to disk
- `from_disk(path)`: Load from disk

## Troubleshooting

### MongoDB Connection Issues

```python
# Check MongoDB is running
# Linux/Mac: ps aux | grep mongod
# Windows: services.msc → look for MongoDB

# Test connection
from pymongo import MongoClient
client = MongoClient("mongodb://127.0.0.1")
print(client.list_database_names())
```

### No Dumps Found

```python
# List and build a dump
available = Wikidata.available_dumps(refresh=True, verbose=True)
date = available[-1]

wd = Wikidata(time=date, stage=WikidataPrepStage.ALMOST_RAW)
wd.build()  # WARNING: Takes hours!
```

### Out of Memory

- Use `InMemoryWikidata` only for small datasets (< 1M triples)
- For large datasets, use MongoDB-backed `Wikidata`
- Increase MongoDB cache size in config file

### Slow Queries

- Ensure MongoDB indexes are created (done automatically during build)
- Use `PREPROCESSED` stage for better query performance
- Batch queries when possible
- Limit result sets

## Development and Testing

The package includes tests in `tests/`:

```bash
# Run tests
pytest packages/wikidata-tools/tests/

# Run specific test
pytest packages/wikidata-tools/tests/test_wikidata_tools_core.py
```

## Background: The `build_wd` Folder

The `build_wd/` subfolder contains complex scripts for downloading and preprocessing Wikidata dumps. These scripts handle:

- Downloading compressed dumps from Wikidata servers or Internet Archive
- Extracting and validating large JSON files
- Parsing Wikidata's complex JSON structure
- Loading data into MongoDB with appropriate indexing
- Preprocessing for optimized queries

**Note**: You don't need to interact with `build_wd` directly - use the high-level `Wikidata.build()` method instead.

## Citation

If you use this package in research, please cite appropriately and acknowledge Wikidata:

```
Wikidata: A free and open knowledge base
https://www.wikidata.org
```

## License

See the repository's LICENSE file for details.

## Contributing

Contributions are welcome! Key areas:

- Performance optimizations
- Additional query patterns
- Better documentation
- Bug fixes

## Related Packages

This package is part of a larger knowledge editing ecosystem:

- **`ke-utils`**: General utilities for knowledge editing
- **`know-edit`**: Knowledge editing algorithms
- **`know-measure`**: Metrics for knowledge evaluation
- **`wikifactdiff`**: Detecting fact changes in Wikidata

## Contact

For issues and questions, please use the project's issue tracker.
