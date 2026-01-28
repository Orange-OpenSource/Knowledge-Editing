#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from ke_utils.globals import STORAGE_FOLDER
from know_edit.data import BALANCING_WIKIFACTDIFF, WikiFactDiff
import pandas as pd
from wikidata_tools.core import Triple, TripleQuery
from wikidata_tools.wikidata import INSTANCE_OF_RELATION, SUBCLASS_OF_RELATION, TempWikidata, WikidataPrepStage
from wikidata_tools.core import EntityContainer
from ke_utils.general import flatten
from itertools import chain
from wikidata_tools.wikidata import InMemoryWikidata
import os.path as osp
from constants import MAX_NUMBER_NEIGHBORS

TEST = False

# Initialize wikidata
raw_old = TempWikidata('20210104', stage=WikidataPrepStage.ALMOST_RAW)
raw_new = TempWikidata('20230227', stage=WikidataPrepStage.ALMOST_RAW)

prep_old = TempWikidata('20210104', stage=WikidataPrepStage.PREPROCESSED)
prep_new = TempWikidata('20230227', stage=WikidataPrepStage.PREPROCESSED)

balancing = BALANCING_WIKIFACTDIFF if not TEST else {'ph_new_1' : 100}
# Collect wikifactdiff
wfd = WikiFactDiff(balance_per_scenario=balancing, filter_out_literal_objects=True, max_number_neighbors=MAX_NUMBER_NEIGHBORS)

# Collect relations
relations_new = raw_new.get_all_relations()
# relations_old = raw_old.get_all_relations()

# relation_examples_old = {rel : raw_old.retrieve_example(rel) for rel in relations_old}
relation_examples_new = {rel : raw_new.retrieve_example(rel) for rel in relations_new}
# relation_examples_old = {x:y for x,y in relation_examples_old.items() if y is not None}
relation_examples_new = {x:y for x,y in relation_examples_new.items() if y is not None}

# Collect random facts
random_facts = pd.read_pickle(osp.join(STORAGE_FOLDER, 'random_facts.pkl'))['triples'].tolist()

# Collect all subject-relation pairs in WikiFactDiff
all_subrels = set(chain(
    map(lambda x : (x.subject, x.relation), flatten(wfd.close_neighbors)),
    map(lambda x : (x.subject, x.relation), random_facts),
    map(lambda x : (x.subject, x.relation), (edit.triples[0] for edit in wfd.edits))
))
all_subjects, all_relations = list(zip(*all_subrels))

# Collect all triples related to the subject-relations pairs
# all_triples_old = list(chain(
#     raw_old.find(TripleQuery(all_subjects, all_relations)), 
#     # raw_old.find(TripleQuery(relations_old))
# ))
all_triples_new = list(chain(
    raw_new.find(TripleQuery(all_subjects, all_relations)), 
    # raw_new.find(TripleQuery(relations_new))
))

# Expand collected triples to objects
def expand_object(triples : list[Triple], wd : TempWikidata) -> None:
    objects = list(set(tr.object for tr in triples))
    triples.extend(wd.find(TripleQuery(objects, [SUBCLASS_OF_RELATION, INSTANCE_OF_RELATION])))
# expand_object(all_triples_old, raw_old)
expand_object(all_triples_new, raw_new)

# Inject aliases
# raw_old.inject_info(all_triples_old)
raw_new.inject_info(all_triples_new)

# Collect all entities in these triples
# all_entities_old = list(EntityContainer.iter_comp_extended(all_triples_old)) + relations_old
all_entities_new = list(EntityContainer.iter_comp_extended(all_triples_new)) + relations_new

# Collect all entities 
# aliases_old = raw_old.get_all_names_of_entity(all_entities_old, show_progress=True)
aliases_new = raw_new.get_all_names_of_entity(all_entities_new, show_progress=True)

# Second pass to extend to entities sharing one label
# all_entities_old = flatten(raw_old.find_from_label(flatten(aliases_old), show_progress=True).values())
all_entities_new = flatten(raw_new.find_from_label(flatten(aliases_new), show_progress=True).values())
# aliases_old = raw_old.get_all_names_of_entity(all_entities_old, show_progress=True)
aliases_new = raw_new.get_all_names_of_entity(all_entities_new, show_progress=True)

# Add alias of all wikiapedia entities (entities in PREPROCESSED wikidata)
all_wikipedia_entities = list(prep_new.iterate_subjects(show_progress=True))
all_entities_new.extend(all_wikipedia_entities)
aliases_new.extend(prep_new.get_all_names_of_entity(all_wikipedia_entities, show_progress=True))

to_dict = lambda x,y: {x_: y_ for x_, y_ in zip(x,y)}
# aliases_old = to_dict(all_entities_old, aliases_old)
aliases_new = to_dict(all_entities_new, aliases_new)

# inmem_old = InMemoryWikidata(all_triples_old, aliases_old, relation_examples_old, True, "20210104", WikidataPrepStage.PREPROCESSED)
inmem_new = InMemoryWikidata(all_triples_new, aliases_new, relation_examples_new, True, "20230227", WikidataPrepStage.PREPROCESSED)

folder = osp.join(STORAGE_FOLDER, 'InMemoryWikidata_dumps')

# inmem_old.save(osp.join(folder, "inmem_old"))
inmem_new.save(osp.join(folder, "inmem_new"))
