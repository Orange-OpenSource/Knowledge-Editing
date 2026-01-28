#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import faulthandler

import pandas as pd


faulthandler.enable()
from concurrent.futures import ThreadPoolExecutor
import os
os.environ.pop('HF_ENDPOINT', None)

from ke_utils.globals import STORAGE_FOLDER
from know_edit.algo import Identity
from know_edit.data import BALANCING_WIKIFACTDIFF, WikiFactDiff
from know_measure.distractor_find import ApproxIdealDistractorFinder
from lm_tools.core import LanguageModel, LogProbability
import numpy as np
from tqdm import tqdm
from verb_tools.core import VerbalizeConfig
from verb_tools.llm import LlmuTempVerbalizerWrapper, LlmuVerbalizer
from verb_tools.options import BlankOut, DateIndicator, Tense
from wikidata_tools.core import Date, Triple
from wikidata_tools.wikidata import InMemoryWikidata, WikidataPrepStage
from know_measure.core import DistKnowMeasure, MeanMetric
import os.path as osp
from copy import copy
from constants import MAX_NUMBER_NEIGHBORS
import torch
from ke_utils.general import flatten
from know_edit.core import Action, Edit


seed = 42
wd_dumps_folder = osp.join(STORAGE_FOLDER, "InMemoryWikidata_dumps")

OLD_DATE = Date.from_string("2021-01")

wfd = WikiFactDiff(balance_per_scenario=BALANCING_WIKIFACTDIFF, filter_out_literal_objects=True, max_number_neighbors=MAX_NUMBER_NEIGHBORS)


kb_new = InMemoryWikidata.from_disk(osp.join(wd_dumps_folder, "inmem_20230227"))
kb_retrieve_example = copy(kb_new)
kb_retrieve_example.stage = WikidataPrepStage.ALMOST_RAW
kb_retrieve_example.register()

present_verb = LlmuTempVerbalizerWrapper(LlmuVerbalizer(kb_retrieve_example, num_verbs=5, tense=Tense.PRESENT))
past_verb = LlmuTempVerbalizerWrapper(LlmuVerbalizer(kb_retrieve_example, num_verbs=5, tense=Tense.PAST))

lm = LanguageModel.from_pretrained_name('EleutherAI/pythia-14m', device_map='cuda:0', torch_dtype=torch.float32)
editor = Identity(lm)

dist_finder_new = ApproxIdealDistractorFinder(kb_new, editor.lm, divergent=True, use_kb_for_type_retrieval=True)
dist_finder_new.load()
know_measure_new = DistKnowMeasure(MeanMetric(np.arange(1,21)), dist_finder_new, cred_func=LogProbability())

eval_present_verb_config = VerbalizeConfig(blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT))
eval_past_verb_config = VerbalizeConfig(blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT), temporal_indicator=DateIndicator(OLD_DATE))

results = []


all_neighbors = [y for x in wfd.close_neighbors for y in x]
old_static_new = flatten([ac2tr[Action.STATIC] + ac2tr[Action.NEW] + ac2tr[Action.OBSOLETE] for ac2tr in map(Edit.group_by_action, wfd.edits)])
report_new = know_measure_new.computability_report(full_report=False, triples=old_static_new + all_neighbors)


# Clean WikiFactDiff
banned_objects_new = set()
banned_subrels_new = set()

banned_objects_new.update(report_new['triples__missing_aliases_objects'])
banned_objects_new.update([x[1] for x in report_new['triples__missing_rev_aliases_objects']])
banned_objects_new.update(report_new['triples__missing_types_objects'])
banned_subrels_new.update(report_new['triples__missing_subrels'])
banned_objects_new.update(report_new['triples__missing_types_tokenlimiter_objects'])

edits = []
close_neighbors = []
class Pass(Exception):
    pass

for i, (edit, neigh) in enumerate(zip(wfd.edits, wfd.close_neighbors)):
    try:
        for tr in edit.triples:
            if tr.object in banned_objects_new:
                raise Pass
            if (tr.subject, tr.relation) in banned_subrels_new:
                raise Pass

        neigh = copy(neigh)
        neigh = [tr for tr in neigh if tr.object not in banned_objects_new and (tr.subject, tr.relation) not in banned_subrels_new]
        if len(neigh) == 0:
            raise Pass
        
        edits.append(edit)
        close_neighbors.append(neigh)
            
    except Pass:
        continue

rand_np = np.random.default_rng(seed)
all_neighbors = np.array([y for x in close_neighbors for y in x])
index = rand_np.integers(low=0, high=len(all_neighbors), size=(len(edits), MAX_NUMBER_NEIGHBORS))
random_neighbors = all_neighbors[index] 
random_facts = pd.read_pickle(osp.join(STORAGE_FOLDER, 'random_facts.pkl'))['triples'].tolist()

def process_one_edit(close_neigh, random_neigh, edit):
    edit: Edit
    for tr in edit.triples:
        present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)
        past_verb.verbalize(tr, eval_past_verb_config, skip_failed_verbalizations=True)
    
    for tr in close_neigh:
        present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)

    for tr in random_neigh:
        present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)

def process_one_fact(fact: Triple):
    present_verb.verbalize(fact, eval_present_verb_config, skip_failed_verbalizations=True)

with ThreadPoolExecutor(max_workers=32) as executor:
    all_verbalizations = list(tqdm(executor.map(process_one_edit, close_neighbors, random_neighbors, edits),
                        total=len(edits),
                        desc='Verbalizing triples using gpt-4o'))
    all_verbalizations_rand = list(tqdm(executor.map(process_one_fact, random_facts),
                        total=len(random_facts),
                        desc='Verbalizing random facts using gpt-4o'))
