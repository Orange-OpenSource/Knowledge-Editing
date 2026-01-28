# know-measure

A Python library for measuring what language models "know" about factual knowledge from knowledge bases. This package introduces "knowledge measures" that quantify the mastery of a language model on a specific individual fact in the form of a triple (subject, relation, object) such as (France, capital, Paris).

## Features

- **Multiple Measurement Strategies**: Credibility-based, distractor-based, and generation-based
- **Temporal Knowledge**: Support for time-sensitive fact verification
- **Integration**: Works seamlessly with wikidata-tools, lm-tools, and verb-tools packages
- **Enormous dataset**: Combining this package with `wikidata-tools` and `verb-tools` enables the assessment if millions of facts from Wikidata where factual queries can be generated automatically with the available verbalizers in `verb-tools`

## Requirement

You need to first install this linux library:

```bash
sudo apt-get install libomp-dev
```
### Environment Variables

Set these environment variables if not already done.

```bash
# Storage folder (for distractor finder indices)
export STORAGE_FOLDER="/path/to/storage"

# For LLM-as-a-Judge
export OPENAI_API_KEY="your-key"
```


## Quick Start

### Basic Credibility Measurement

Use the log-probability of the answer given the query as a knowledge measure 

```python
from lm_tools.core import LanguageModel, LogProbability
from verb_tools.core import Template
from know_measure.core import CredKnowMeasure
from wikidata_tools.core import Relation, Entity, TripleComp, Triple

# Load a language model
lm = LanguageModel.from_pretrained_name("gpt2", device_map="auto")

france = Entity("Q142", "France")
capital = Relation("P36", "capital")
paris = Entity("Q90", "Paris")
template = Template("The capital of [SUB] is [OBJ]", relation=capital)
template.inject(france, paris)
fact = Triple(france, capital, paris)

# Create a fact verbalization
template1 = Template("The capital of [SUB] is [OBJ]", Relation('capital'), subject=france, object=paris)

# Measure knowledge on the template level --> Compute P(Paris | The capital of France is)
know_measure = CredKnowMeasure(cred_func=LogProbability(), compute_on=TripleComp.OBJECT)
result = know_measure.measure_temp(lm, template1)

print(f"Knowledge score: {result.result:.2f} = P(Paris | The capital of France is)")

# Measure knowledge at the triple level --> Multiple statements of the same fact are performed and then the score of each statement is averaged to get the triple-level score 
template2 = Template("[SUB]'s capital is [OBJ]", Relation('capital'))
template1.clear()
result = know_measure.measure_fact(lm, fact, [template1, template2])
print(f"Knowledge score (averaged over two verbalizations): {result.result:.2f}")
```

### Distractor-Based Measurement (RECOMMENDED)

This class of knowledge measures relies on the **ranking principle** that posits that *knowledge is displayed through the capacity of a language model to rank the correct answer above all incorrect alternatives given a factual query*.

The incorrect alternatives are called *distractors*. The principle is applied as follows: we verify that P(correct | query) > P(distractor | query) for all distractors.

However, the set of possible distractors can be huge. For example, consider the query "The president of the US is ___", the set of distractors are all humans that are not currently president of the US; in Wikidata alone, there are millions of "human" entities. To alleviate this problem, the idea is to try to find the most probable distractors to the model and verify that the correct answer beats these "optimal" distractors. More details in our [paper](https://aclanthology.org/2025.coling-main.537/).

Here is an example with a baseline approach (random sampling from the distractor set):

```python
from lm_tools.core import LanguageModel, LogProbability
from verb_tools.core import Template
from wikidata_tools.core import Entity, Relation, Date
from wikidata_tools.wikidata import TempWikidata, WikidataPrepStage
from know_measure.core import DistKnowMeasure, StrictMetric
from know_measure.distractor_find import ApproxIdealDistractorFinder, RandomDistractorFinder

# Load knowledge base
kb = TempWikidata("20210104", WikidataPrepStage.PREPROCESSED) # Do not use WikidataPrepStage.ALMOST_RAW (the scale is too big and does not fit memory)
kb.build_and_load() # Download the Wikidata dump and push it to MongoDB and preprocess it.

lm = LanguageModel.from_pretrained_name("gpt2", device_map="auto")

# Create distractor finder
distractor_finder = ApproxIdealDistractorFinder(kb, lm) # Tool to find the most probable distractors to the model
distractor_finder.build_and_load()

# Create knowledge measure
know_measure = DistKnowMeasure(
    agg=StrictMetric(n=5),  # Compare against 5 distractors. StrictMetric means the correct answer needs beat all distractors.
    obj_dist_finder=distractor_finder,
    cred_func=LogProbability(),
    compute_cred_on_object=True
)

# Create fact
france = Entity("Q142", "France") # Q___ are Wikidata entity identifiers. They are mandatory to identify them in the Wikidata Knowledge Graph
capital = Relation("P36", "capital")
paris = Entity("Q90", "Paris")
template = Template("The capital of [SUB] is [OBJ]", relation=capital)
template.inject(france, paris)

# Measure
result = know_measure.measure_temp(lm, template)
print(f"Knowledge assessment of: {template}")
print(f"Score vs distractors: {result.result[0]:.3f}")
print(f"Distractors: {[d.label for d in result.neighbors[:5]]}\n\n")

# Measure with a temporal context (distractors change with respect to the temporal reference)
template = Template("In 1700, the capital of [SUB] was [OBJ]", relation=capital) # You can use WikiFactDiff verbalizer (verb-tools package) to automate the verbalization of facts.
versailles = Entity('Q621', 'Versailles')
template.inject(france, versailles)
template.time = Date.from_string('1700')
result = know_measure.measure_temp(lm, template) # Paris will be in the set of distractors (not valid in 1700)
print(f"Knowledge assessment of: {template}")
print(f"Score vs distractors: {result.result[0]:.3f}")
print(f"Distractors: {[d.label for d in result.neighbors[:5]]}")
```


#### Other Distractor Finders

##### SimilarityDistractorFinder

Finds entities that are semantically similar to the correct answer similar based on their relationships within the knowledge graph.

```python
from know_measure.distractor_find import SimilarityDistractorFinder

finder = SimilarityDistractorFinder(kb=kb)
finder.build_and_load()
```

##### ApproxIdealDistractorFinder (RECOMMENDED)

Finds entities that the model itself finds most plausible using beam search constrained on the grammar describing the set of distractors.

```python
from know_measure.distractor_find import ApproxIdealDistractorFinder

finder = ApproxIdealDistractorFinder(
    kb=kb,
    lm=lm
)

finder.build_and_load()
```

**Features**:
- Model-specific distractors
- Uses beam search to find most likely distractors
- Creates hardest possible test for the model

### Generation-Based Measures

#### GreddyCheck

Binary check - does greedy generation produce the correct answer?

```python
from know_measure.generation import GreddyCheck

km = GreddyCheck(wd=wikidata)
result = km.measure_temp(lm, template)
# result.result is 1.0 or 0.0
```

#### RougeLKnowMeasure

Uses beam search + ROUGE-L score to measure answer quality.

```python
from know_measure.generation import RougeLKnowMeasure

km = RougeLKnowMeasure(wd=wikidata, num_beams=5)
result = km.measure_temp(lm, template)
# result.result is ROUGE-L F1 score (0.0 to 1.0)
```

#### BERTScoreKM

Uses BERT embeddings for semantic similarity.

```python
from know_measure.generation import BERTScoreKM

km = BERTScoreKM(wd=wikidata, num_beams=5)
result = km.measure_temp(lm, template)
# result.result is BERTScore (0.0 to 1.0)
```

#### PrecisionAtN

Checks if correct token appears in top-N predictions.

```python
from know_measure.generation import PrecisionAtN

km = PrecisionAtN(wd=wikidata, n=10)
result = km.measure_temp(lm, template)
# result.result is 1.0 if in top-N, else 0.0
```

#### LLMAsAJudgeKM

Uses GPT-3.5 to judge answer correctness.
Don't forget to set the environment variable `OPENAI_API_KEY`.

```python
from know_measure.generation import LLMAsAJudgeKM

km = LLMAsAJudgeKM(
    wd=wikidata,
    num_beams=5,
)
result = km.measure_temp(lm, template)
# result.result is 1.0 (correct) or 0.0 (incorrect)
```

**Requirements**: `OPENAI_API_KEY` environment variable.

## Examples

Comprehensive Jupyter notebook examples are available in the `examples/` directory:

1. **[01_measuring_knowledge.ipynb](examples/01_measuring_knowledge.ipynb)**
   - An overview of available knowledge measures
