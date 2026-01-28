# verb-tools

A Python library for verbalizing semantic triples (facts) into natural language using templates. Control tense, temporal context, formatting, and access over 1000 pre-built relation templates.

## 🌟 Features

- **Template-based Verbalization**: Convert structured triples to natural language sentences (1000+ Wikidata relations with multiple paraphrases per relation).
- **LLM-based Verbalization**: Do the same using LLMs (tested with GPT-4o)
- **Flexible Configuration**: Control verb tense, temporal indicators, date/quantity formatting

## 🚀 Quick Start

### Using WikiFactDiff Verbalizer (1000+ Pre-built Templates)
The WikiFactDiff verbalizer generates declarative statements such as "The capital of France is Paris".

```python
from verb_tools.wikifactdiff import WikiFactDiffVerbalizer, WFDVerbVersion
from verb_tools.core import VerbalizeConfig

# Load WikiFactDiff verbalizer
verbalizer = WikiFactDiffVerbalizer()

# Verbalize with configuration
config = VerbalizeConfig(max_num_verbs=5)
verbalizations = verbalizer.verbalize(triple, config)

for verb in verbalizations:
    print(verb.text)
```

### Using LLM-based Verbalizer (1000+ Pre-built Templates)
The available LLM-based verbalizer generates question-answer pairs such as "What is the capital of France? Paris".

```python
from verb_tools.wikifactdiff import WikiFactDiffVerbalizer, WFDVerbVersion
from verb_tools.core import VerbalizeConfig

# Load LLM verbalizer
verbalizer = LlmuTempVerbalizerWrapper(LlmuVerbalizer(kb_retrieve_example, num_verbs=5, tense=Tense.PRESENT))

# Verbalize with configuration
config = VerbalizeConfig(max_num_verbs=5)
verbalizations = verbalizer.verbalize(triple, config)



for verb in verbalizations:
    print(verb.text)
```

### Advanced Configuration

```python
from verb_tools.core import VerbalizeConfig
from verb_tools.options import Tense, DateIndicator, DateStyle, DatePrecision
from wikidata_tools.core import Date
from ke_utils.glob_core import TimeUnit

# Control tense and add temporal context
config = VerbalizeConfig(
    verb_tense=Tense.PAST,
    temporal_indicator=DateIndicator(Date.from_string('2020-05-15')),
    date_style=DateStyle.MONTH_LETTER_AMERICAN,
    max_num_verbs=3
)

verbalizations = verbalizer.verbalize(triple, config)
# Output: "On May 15, 2020, the capital of France was Paris"
```

## 📚 Documentation

### Core Classes

#### `Template`
Represents a verbalization pattern with placeholders `[SUB]` and `[OBJ]`.

```python
# Create from string
template = Template.from_string('[SUB] is the capital of [OBJ]', relation)

# Access properties
template.text          # Full verbalized text
template.relation      # Associated relation
template.order         # Order.STRAIGHT or Order.REVERSE
template.ends_with     # TripleComp.SUBJECT or TripleComp.OBJECT
```

#### `Verbalizer`
Base class for all verbalizers. Converts triples to natural language.

**Available Verbalizers:**
- `Relation2TemplatesVerbalizer`: Use custom template dictionaries
- `WikiFactDiffVerbalizer`: Use pre-built WikiFactDiff templates
- `LlmuTempVerbalizerWrapper`: Use LLMs

#### `VerbalizeConfig`
Configuration options for controlling verbalization behavior.

**Main Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `max_num_verbs` | int | Limit number of verbalizations |
| `verb_tense` | Tense | Control verb tense (PRESENT, PAST, FUTURE) |
| `temporal_indicator` | TempIndicator | Add temporal context (e.g., "In 2023, ____") |
| `date_precision` | DatePrecision | Control date precision (YEAR, MONTH, DAY) |
| `date_style` | DateStyle | Date formatting style (e.g., Amercian, British) |
| `quantity_precision` | QuantityPrecision | Quantity significant digits |
| `ends_with` | TripleComp | Filter by ending component (Subject or Object) |

### Verbalization Options

#### Tense Control

```python
from verb_tools.options import Tense

# Present tense (default)
config = VerbalizeConfig(verb_tense=Tense.PRESENT)
# "France has Paris as its capital"

# Past tense
config = VerbalizeConfig(verb_tense=Tense.PAST)
# "France had Paris as its capital"

# Future tense
config = VerbalizeConfig(verb_tense=Tense.FUTURE)
# "France will have Paris as its capital"
```

#### Temporal Indicators

```python
from verb_tools.options import DateIndicator, PeriodIndicator
from wikidata_tools.core import Date, Interval

# Date indicator
date = Date.from_string('2023-05-15')
config = VerbalizeConfig(
    verb_tense=Tense.PAST,
    temporal_indicator=DateIndicator(date)
)
# "On May 15, 2023, France had Paris as its capital"

# Period indicator
interval = Interval(Date.from_string('2020'), Date.from_string('2023'))
config = VerbalizeConfig(
    verb_tense=Tense.PAST,
    temporal_indicator=PeriodIndicator(interval)
)
# "Between 2020 and 2023, France had Paris as its capital"
```

#### Date Formatting

```python
from verb_tools.options import DateStyle, DatePrecision
from ke_utils.glob_core import TimeUnit

# American style: "May 15, 2023"
config = VerbalizeConfig(
    date_style=DateStyle.MONTH_LETTER_AMERICAN,
    date_precision=DatePrecision(TimeUnit.DAY)
)

# Classic style: "15 May 2023"
config = VerbalizeConfig(date_style=DateStyle.MONTH_LETTER_CLASSIC)

# ISO format: "2023-05-15"
config = VerbalizeConfig(date_style=DateStyle.RAW_HYPHEN)

# Year only: "2023"
config = VerbalizeConfig(date_precision=DatePrecision(TimeUnit.YEAR))
```

#### Quantity Formatting

```python
from verb_tools.options import QuantityPrecision
from wikidata_tools.core import Quantity

population = Quantity(2_165_423)

# Full precision: "2165423"
config = VerbalizeConfig(quantity_precision=None)

# 3 significant digits: "2.16 M"
config = VerbalizeConfig(quantity_precision=QuantityPrecision(3))

# 4 significant digits: "2.165 M"
config = VerbalizeConfig(quantity_precision=QuantityPrecision(4))
```

#### Creating Templates (Blank-outs)

```python
from verb_tools.options import BlankOut
from wikidata_tools.core import TripleComp

# Blank out object (for cloze tasks)
config = VerbalizeConfig(blank_outs=(BlankOut.OBJECT,))
# "The capital of France is [OBJ]"

# Blank out subject
config = VerbalizeConfig(blank_outs=(BlankOut.SUBJECT,))
# "The capital of [SUB] is Paris"

# Filter by ending
config = VerbalizeConfig(ends_with=TripleComp.OBJECT)
# Only templates ending with the object
```

## 🎓 Examples

Comprehensive Jupyter notebook examples are available in the `examples/` directory:

1. **[01_basic_verbalization.ipynb](examples/01_basic_verbalization.ipynb)**
   - Introduction to templates and verbalizers
   - Basic configuration options

2. **[02_available_verbalizers.ipynb](examples/02_available_verbalizers.ipynb)**
   - Using the WikiFactDiff verbalizer
   - 1000+ pre-built Wikidata relations templates
   - Using LLM-based verbalizer

3. **[03_advanced_configuration.ipynb](examples/03_advanced_configuration.ipynb)**
   - Verb tense control
   - Temporal indicators (dates and periods)
   - Date and quantity formatting
   - Combining multiple options

## 🎯 Use Cases

- **Knowledge Graph Verbalization**: Convert KG triples to readable text
- **Data-to-Text Generation**: Generate natural language from structured data
- **Question Answering**: Create questions from facts
- **Fact Verification**: Generate claims for fact-checking systems
- **Dataset Augmentation**: Create diverse paraphrases for training data
- **Cloze Task Generation**: Create fill-in-the-blank exercises
- **Knowledge Updating**: Verbalize edited facts and train an LLM on them to update its knowledge

---