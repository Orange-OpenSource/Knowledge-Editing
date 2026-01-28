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
import pickle
import os
import shutil
import signal
import sys
import time
import os.path as osp
from ke_utils.globals import STORAGE_FOLDER
import pandas as pd

from ke_utils.general import dump_one_pickle, flatten, load_many_pickle, select_index, shuffle_in_unison
from ke_utils.glob_core import TimeUnit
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
from constants import MAX_NUM_VERBS, MAX_NUMBER_NEIGHBORS, STUDIED_ALGOS, STUDIED_MODELS, MODEL2HFNAME, EDIT_BATCH_SIZE
import argparse
from know_measure.core import DistKnowMeasure, MeanMetric
from copy import copy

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

parser.add_argument('--batch_size', type=int, default=64,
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
                    choices=['continuous_edit_shuffle-mult_verb', 'single_edit-single_verb', 
                             'single_edit-mult_verb', 'continuous_edit_order-mult_verb'],
                    default='single_edit-mult_verb')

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
single_edit = experiment.startswith('single')
print('Job ends at timestamp %s' % end_time)

path = os.environ.get('EXPERIMENT_OUTPUT_KM_PATH', './know-edit-measures')
random_facts_path = osp.join(STORAGE_FOLDER, 'random_facts.pkl')
os.makedirs(path, exist_ok=True)
# config_str = "%s__%s__%s__%s__%s" % (algo_name, model_name, nedits, seed, experiment)
filepath = "%s__%s__%s__%s__%s.pkl" % (algo_name, model_name, nedits, seed, experiment)
filepath = osp.join(path, filepath)
print('Filepath: %s' % filepath)

# if os.path.exists(save_directory):
#     print('Model with config %s already edited.' % config_str)
#     exit(0)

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

editor = None
if algo_name not in ['GROME', 'IDENTITY', 'PROMPT']:
    for possible_name in STUDIED_MODELS[model_name]:
        yaml_file = possible_name + '.yaml'
        try:
            editor = EasyEditAlgorithm(algo_name, yaml_file, present_verb, edit_batch_size=EDIT_BATCH_SIZE)
            break
        except FileNotFoundError:
            pass
else:
    lm = LanguageModel.from_pretrained_name(MODEL2HFNAME[model_name], device_map='auto', torch_dtype=torch.float32)
    if algo_name == 'GROME':
        for possible_name in STUDIED_MODELS[model_name]:
            yaml_file = possible_name + '.yaml'
            try:
                hparams = HPARAMS_ALG_DICT['ROME'].from_hparams(osp.join(HPARAMS_FOLDER, 'ROME', possible_name + '.yaml'))
                editor = GROME(lm, hparams, present_verb)
                break
            except FileNotFoundError:
                continue
    elif algo_name == 'IDENTITY':
        editor = Identity(lm)
    elif algo_name == 'PROMPT':
        lm = PromptedLanguageModel(lm, '')
        editor = PROMPT(lm, PROMPTHyperParams(lm.precision), present_verb)

assert editor is not None, "EasyEdit Editor couldn't be initialized with argument algorithm_name=%s and model_name=%s" % (algo_name, model_name)


dist_finder_new = ApproxIdealDistractorFinder(kb_new, editor.lm, divergent=True, use_kb_for_type_retrieval=True)
dist_finder_new.load()
know_measure_new = DistKnowMeasure(MeanMetric(np.arange(1,21)), dist_finder_new, cred_func=LogProbability())

eval_present_verb_config = VerbalizeConfig(max_num_verbs=MAX_NUM_VERBS, blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT))
eval_past_verb_config = VerbalizeConfig(max_num_verbs=MAX_NUM_VERBS, blank_outs=(BlankOut.OBJECT, BlankOut.SUBJECT), temporal_indicator=DateIndicator(OLD_DATE))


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

def get_random_facts():
    get_sr = lambda triple: (triple.subject, triple.relation)
    sr_edited = set(get_sr(edit.triples[0]) for edit in edits)
    df = pd.read_pickle(random_facts_path)
    # Filter edited facts
    mask = df['triples'].apply(lambda x : (x.subject, x.relation) not in sr_edited)
    df = df[mask]
    return df['triples'].values
rand_np = np.random.default_rng(seed)
random_facts = np.array(get_random_facts())
print('NUMBER OF RANDOM FACTS AVAILABLE: %s' % len(random_facts))
index = rand_np.integers(low=0, high=len(random_facts), size=(len(edits), MAX_NUMBER_NEIGHBORS))
random_neighbors = random_facts[index] 

if nedits < 0:
    nedits = len(edits)

index, _ = train_test_split(np.arange(len(edits)), train_size=nedits, random_state=seed, stratify=update_scenarios)
print("First indices of selected WikiFactDiff edits (for sync check between editing and evaluation):", index[:20])
edits, close_neighbors, random_neighbors, update_scenarios = select_index(edits, index), select_index(close_neighbors, index), random_neighbors[index], select_index(update_scenarios, index)
edits, close_neighbors, random_neighbors, update_scenarios = shuffle_in_unison(edits, close_neighbors, random_neighbors, update_scenarios, seed=42)
already_done_edits = set(load_already_done())

print("Editing starts...")
for i, (edit, close_neigh, random_neigh, scenario) in enumerate(zip(tqdm(edits), close_neighbors, random_neighbors, update_scenarios)):
    if edit in already_done_edits:
        print('Edit %s already done. Skipping.' % i)
        continue
    if time.time() > end_time:
        exit(42)
    t = time.time()
    editor.edit(edit)
    execution_time = time.time() - t
    measures_now = []
    measures_old = []
    edit: Edit
    ac2tr = edit.group_by_action()
    lm = editor.lm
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
        'execution_time' : execution_time,
        'scenario': scenario,
        'measures_now' : measures_now,
        'measures_old' : measures_old,
        'measures_close_neighbors' : measures_close_neighbors,
        'measures_rand_neighbors': measures_rand_neighbors
    }

    dump_one_pickle(filepath, result)
    editor.reset()
