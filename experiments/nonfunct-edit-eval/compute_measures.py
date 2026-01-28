#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import hashlib
import os
import signal
import sys
import time
import shutil
import os.path as osp
from ke_utils.globals import STORAGE_FOLDER
import pandas as pd

from ke_utils.general import dump_one_pickle, flatten, load_many_pickle, select_index
from ke_utils.glob_core import Precision, TimeUnit
from know_edit.algo import GROME, PROMPT, Identity, PROMPTHyperParams
from know_edit.core import Action, Edit
from know_edit.data import BALANCING_WIKIFACTDIFF, WikiFactDiff
from know_edit.easyedit_algo import EasyEditAlgorithm
from easyedit.editors import HPARAMS_ALG_DICT
from easyedit.globals import HPARAMS_FOLDER
from know_measure.distractor_find import ApproxIdealDistractorFinder
from lm_tools.core import LanguageModel, LogProbability, PromptedLanguageModel
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from tqdm import tqdm
from verb_tools.core import VerbalizeConfig
from verb_tools.llm import LlmuTempVerbalizerWrapper, LlmuVerbalizer
from verb_tools.options import BlankOut, DateIndicator, Tense
from wikidata_tools.core import Date
from wikidata_tools.wikidata import InMemoryWikidata, WikidataPrepStage
from constants import MAX_NUM_VERBS, MAX_NUMBER_NEIGHBORS, STUDIED_ALGOS, STUDIED_MODELS, MODEL2HFNAME
import argparse
from know_measure.core import DistKnowMeasure, MeanMetric
from transformers import AutoTokenizer, AutoModelForCausalLM
from copy import copy


def sigterm_handler(_signo, _stack_frame):
    sys.exit(42)

signal.signal(signal.SIGTERM, sigterm_handler)

def load_already_done():
    try:
        results = load_many_pickle(filepath)
        edits = list(map(lambda x : x['edit'], results))
    except FileNotFoundError:
        edits = []
    return edits

parser = argparse.ArgumentParser("Evaluation of knowledge editing algorithms")

parser.add_argument('--algo', type=str, required=True, choices=STUDIED_ALGOS,
                    help='Editing Algorithm to evaluate')

parser.add_argument('--model', type=str, required=True, choices=STUDIED_MODELS.keys(),
                    help='Language model to edit')

parser.add_argument('--seed', type=int, required=True,
                    help='Seed used to shuffle edits and to select random neighbors.')

parser.add_argument('--nedits', type=int, required=True,
                    help='Number of edits to perform')

parser.add_argument('--batch_size', type=int, default=96,
                    help='Batch size used in the knowledge measure')

parser.add_argument('--present_time', type=str, required=True,
                    help="The present time to which to update the model (Format: YYYYMMDD)")

parser.add_argument('--past_time', type=str, required=True,
                    help="The time when the model was trained (Format: YYYYMMDD)")

parser.add_argument('--timelimit', type=int, required=False,
                    help='Timelimit of this job. After this time duration passes, the process exits with an exit code 42. Defaults to +infinity (no timelimit)',
                    default=float('inf'))

parser.add_argument('--experiment', type=str, required=False,
                    help='Type of experiment to perform',
                    choices=['continuous_edit_shuffle-mult_verb', 'continuous_edit_order-mult_verb'],
                    default='continuous_edit_shuffle-mult_verb')

to_date = lambda x : Date(
                np.datetime64("-".join((x[:-4], x[-4:-2], x[-2:])))
            )

args = parser.parse_args()
algo_name = args.algo
model_name = args.model
seed = args.seed
nedits = args.nedits
batch_size = args.batch_size
present_time = args.present_time
past_time = args.past_time
present_date = to_date(present_time)
past_date = to_date(past_time)
end_time = time.time() + args.timelimit
experiment = args.experiment
print('Job ends at timestamp %s' % end_time)

if algo_name == "PROMPT":
    batch_size = 8

model_directory = os.environ.get('EXPERIMENT_OUTPUT_MODEL_PATH', './know-edit-models')
model_config = "%s__%s__%s__%s__%s" % (algo_name, model_name, nedits, seed, experiment)
model_path = osp.join(model_directory, model_config)
output_path = os.environ.get('EXPERIMENT_OUTPUT_KM_PATH', './know-edit-measures')
random_facts_path = osp.join(STORAGE_FOLDER, 'random_facts.pkl')


if algo_name not in ("PROMPT", "IDENTITY"):
    assert osp.exists(model_path), "Language Model %s still not edited." % model_config

os.makedirs(output_path, exist_ok=True)
filepath = osp.join(output_path, "%s__%s__%s__%s.pkl" % (algo_name, model_name, nedits, seed))
print('Filepath: %s' % filepath)

# if os.path.exists(filepath):
#     print('Computation already done.')
#     exit(0)

already_done_edits = set(load_already_done())

wd_dumps_folder = osp.join(STORAGE_FOLDER, "InMemoryWikidata_dumps")

OLD_DATE = Date.from_string("%s-%02d" % (past_date.year, past_date.month))

wfd = WikiFactDiff(balance_per_scenario=BALANCING_WIKIFACTDIFF, 
                   filter_out_literal_objects=True, 
                   max_number_neighbors=MAX_NUMBER_NEIGHBORS,
                   version='%s-%s_legacy' % (past_time, present_time))


kb_new = InMemoryWikidata.from_disk(osp.join(wd_dumps_folder, "inmem_%s" % present_time))
kb_retrieve_example = copy(kb_new)
kb_retrieve_example.stage = WikidataPrepStage.ALMOST_RAW
kb_retrieve_example.register()

present_verb = LlmuTempVerbalizerWrapper(LlmuVerbalizer(kb_retrieve_example, num_verbs=5, tense=Tense.PRESENT))
past_verb = LlmuTempVerbalizerWrapper(LlmuVerbalizer(kb_retrieve_example, num_verbs=5, tense=Tense.PAST))

if algo_name in ("IDENTITY", "PROMPT"):
    lm = LanguageModel.from_pretrained_name(MODEL2HFNAME[model_name], device_map='cuda:0', torch_dtype=torch.float32)
else:
    if algo_name != 'LoRA':
        hf_model = torch.load(model_path).cuda()
        if algo_name == 'GRACE':
            # Special case for GRACE
            hf_model.config.vocab_size = hf_model.model.config.vocab_size
    else:
        hf_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).cuda()
    hf_tokenizer = AutoTokenizer.from_pretrained(MODEL2HFNAME[model_name])
    lm = LanguageModel(hf_model, hf_tokenizer)

if algo_name == "PROMPT":
    lm = PromptedLanguageModel(lm, '')
    editor = PROMPT(lm, PROMPTHyperParams(lm.precision), present_verb)
else:
    editor = None

dist_finder_new = ApproxIdealDistractorFinder(kb_new, lm, divergent=True, use_kb_for_type_retrieval=True)
dist_finder_new.load()
know_measure_new = DistKnowMeasure(MeanMetric(np.arange(1,21)), dist_finder_new, cred_func=LogProbability())

eval_present_verb_config = VerbalizeConfig(max_num_verbs=MAX_NUM_VERBS, blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT))
eval_past_verb_config = VerbalizeConfig(max_num_verbs=MAX_NUM_VERBS, blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT), temporal_indicator=DateIndicator(OLD_DATE))


all_neighbors = [y for x in wfd.close_neighbors for y in x]
old_static_new = flatten([ac2tr[Action.STATIC] + ac2tr[Action.NEW] + ac2tr[Action.OBSOLETE] for ac2tr in map(Edit.group_by_action, wfd.edits)])

def get_random_facts():
    get_sr = lambda triple: (triple.subject, triple.relation)
    sr_edited = set(get_sr(edit.triples[0]) for edit in wfd.edits)
    df = pd.read_pickle(random_facts_path)
    # Filter edited facts
    mask = df['triples'].apply(lambda x : (x.subject, x.relation) not in sr_edited)
    df = df[mask]
    return df['triples'].tolist()
random_facts = get_random_facts()
print('NUMBER OF RANDOM FACTS AVAILABLE: %s' % len(random_facts))

report_new = know_measure_new.computability_report(full_report=False, triples=old_static_new + all_neighbors + random_facts)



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
update_scenarios = []
class Pass(Exception):
    pass

for i, (edit, neigh, upd_sc) in enumerate(zip(wfd.edits, wfd.close_neighbors, wfd.update_scenario)):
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
        update_scenarios.append(upd_sc)
            
    except Pass:
        continue


random_facts = [fact for fact in random_facts if (fact.subject, fact.relation) not in banned_subrels_new and fact.object not in banned_objects_new]
rand_np = np.random.default_rng(seed)
index = rand_np.integers(low=0, high=len(random_facts), size=(len(edits), MAX_NUMBER_NEIGHBORS))
random_neighbors = np.array(random_facts)[index]



index, _ = train_test_split(np.arange(len(edits)), train_size=nedits, random_state=seed, stratify=update_scenarios)
print("First indices of selected WikiFactDiff edits (for sync check between editing and evaluation):", index[:20])
edits, close_neighbors, random_neighbors, update_scenarios = select_index(edits, index), select_index(close_neighbors, index), random_neighbors[index], select_index(update_scenarios, index)

if editor is not None:
    edit_merge = Edit.merge(edits)
    editor.edit(edit_merge)
    edit_merge.shuffle(seed=42)

for edit, close_neigh, random_neigh, scenario in zip(tqdm(edits), close_neighbors, random_neighbors, update_scenarios):
    if edit in already_done_edits:
        print('Edit %s already done. Skipping.' % i)
        continue
    if time.time() > end_time:
        exit(42)

    measures_now = []
    measures_old = []
    edit: Edit
    ac2tr = edit.group_by_action()
    for tr in edit.triples:
        templates_now = present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)
        measure_now = know_measure_new.measure_fact(lm, tr, templates_now, batch_size=batch_size, 
                                                    additional_correct_objects=ac2tr[Action.NEW] + ac2tr[Action.STATIC],
                                                    additional_distractors=ac2tr[Action.OBSOLETE]
                                                )
        measures_now.append(measure_now)

        templates_old = past_verb.verbalize(tr, eval_past_verb_config, skip_failed_verbalizations=True)
        measure_old = know_measure_new.measure_fact(lm, tr, templates_old, batch_size=batch_size,
                                                    additional_correct_objects=ac2tr[Action.OBSOLETE] + ac2tr[Action.STATIC],
                                                    additional_distractors=ac2tr[Action.NEW])
        measures_old.append(measure_old)
    
    measures_close_neighbors = []
    for tr in close_neigh:
        templates = present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)
        for temp in templates:
            temp.time = OLD_DATE
        measure = know_measure_new.measure_fact(lm, tr, templates, batch_size=batch_size)
        measures_close_neighbors.append(measure)

    measures_rand_neighbors = []
    for tr in random_neigh:
        templates = present_verb.verbalize(tr, eval_present_verb_config, skip_failed_verbalizations=True)
        for temp in templates:
            temp.time = OLD_DATE
        measure = know_measure_new.measure_fact(lm, tr, templates, batch_size=batch_size)
        measures_rand_neighbors.append(measure)
    
    result = {
        'error': False,
        'edit' : edit,
        'scenario': scenario,
        'measures_now' : measures_now,
        'measures_old' : measures_old,
        'measures_close_neighbors' : measures_close_neighbors,
        'measures_rand_neighbors': measures_rand_neighbors
    }

    dump_one_pickle(filepath, result)
