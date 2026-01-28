#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import ast
from collections import defaultdict
import itertools
import random
import re
from typing import Iterator
from know_edit.core import Action, Edit
import numpy as np
from wikidata_tools.core import Date, Entity, Interval, Quantity, Relation, String, TimedTriple, Triple, Unit
from .evaluate.dsets.wikifactdiff import WikiFactDiffDataset, get_scenario
from collections import defaultdict
import itertools



N_EDIT_PER_SCENARIO = 300
BALANCING_WIKIFACTDIFF = {
    'oblivion_1': N_EDIT_PER_SCENARIO,
    'oblivion_1+': N_EDIT_PER_SCENARIO,
    'add_info_1': N_EDIT_PER_SCENARIO,
    'add_info_1+': N_EDIT_PER_SCENARIO,
    'other': N_EDIT_PER_SCENARIO,
    'replacement': N_EDIT_PER_SCENARIO,
    'ph_new_1': N_EDIT_PER_SCENARIO,
    'ph_new_1+': N_EDIT_PER_SCENARIO,
    'add_new_info_1': N_EDIT_PER_SCENARIO,
    'add_new_info_1+': N_EDIT_PER_SCENARIO,
}

def extract_and_remove_numbers(input_string: str) -> tuple[list[int|float], str]:
    # Regex to match integers, floats, and scientific notation
    matches = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', input_string)
    # Convert matches to integers or floats
    numbers = [float(num) if '.' in num or 'e' in num.lower() else int(num) for num in matches]
    # Remove all matched numbers from the string
    modified_string = re.sub(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', '', input_string)
    return numbers, modified_string

def infer_entity(obj_dict : dict) -> Entity | Quantity | String | Date:
    if obj_dict.get('id') is not None:
        return Entity(**adapt_ent_dict(obj_dict))
    desc = obj_dict.get('description', obj_dict.get('desc'))
    label = obj_dict.get('label')
    if desc == 'Date':
        return Date.from_string(label)
    elif desc == 'Quantity':
        numbers, label_ = extract_and_remove_numbers(label)
        assert len(numbers) == 1
        if len(label_):
            unit = Unit(label_, label_)
        else:
            unit = None
        return Quantity(numbers[0], unit)
    else:
        return String(label)

def adapt_ent_dict(ent_dict):
    ent_dict["description"] = ent_dict.pop('desc', ent_dict.get('description'))
    return ent_dict

def extract_interval(row):
    try:
        interval = row.pop("validity_period")
    except KeyError:
        interval = None, None
    start, end = interval
    to_date = lambda x : None if x is None or x == 'None' else Date.from_string(x)
    start, end = to_date(start), to_date(end)
    if interval is not None:
        interval = Interval(start, end)
    return interval

class WikiFactDiff:
    def __init__(self, balance_per_scenario: dict[str, int] | None = None, filter_out_literal_objects: bool = False, max_number_neighbors=10, 
                 version='20210104-20230227_legacy', path=None):
        if path is not None:
            version = None
        is_legacy = version is not None and version.endswith('_legacy') or path is not None and path.endswith('_legacy')
        # condition_on_entities is a boolean function that decide which neighbor facts should be kept based on the object of the triple
        data = WikiFactDiffDataset(version=version, path=path).data
        self.update_scenario = data.apply(get_scenario, axis=1).values
        if filter_out_literal_objects:
            # Filter out objects that are Dates, Quantities, etc.
            mask = data['objects'].apply(lambda x: x[0].get('id') is not None)
            data = data[mask]
            self.update_scenario = self.update_scenario[mask]
        if balance_per_scenario is not None:
            list_edits_per_scenario = defaultdict(list)
            for i, s in enumerate(self.update_scenario):
                if len(list_edits_per_scenario[s]) < balance_per_scenario.get(s, -float('inf')):
                    list_edits_per_scenario[s].append(i)

                if all(len(list_edits_per_scenario[k]) >= v for k,v in balance_per_scenario.items()):
                    break
            cat = list(itertools.chain(*list_edits_per_scenario.values()))
            data = data.iloc[cat]
            self.update_scenario = self.update_scenario[cat]
        self.edits : list[Edit] = []
        self.close_neighbors = []
        rand = random.Random(42)
        rand_np = np.random.default_rng(42)
        kept_index = []
        for i, (_, row) in enumerate(data.iterrows()):
            triples, actions = [], []
            neighbors = []
            subject = Entity(**adapt_ent_dict(row['subject']))
            relation = Relation(**adapt_ent_dict(row['relation']))
            for obj_dict in row['objects']:
                decision = obj_dict.pop('decision')
                if decision == 'new':
                    action = Action.NEW
                elif decision == 'obsolete':
                    action = Action.OBSOLETE
                elif decision == 'static':
                    action = Action.STATIC
                else:
                    raise Exception('Decision "%s" corresponds to no known Action from the list of defined actions: %s' % 
                                    (decision, [a.name for a in Action]))        
                obj = infer_entity(obj_dict)
                interval = extract_interval(row)
                triples.append(TimedTriple(subject, relation, obj, interval))
                actions.append(action)
            
            for neigh in row["neighborhood"][:max_number_neighbors]:
                if not is_legacy:
                    neigh_dict = neigh['object']
                    neigh_dict.pop('prompt', None)
                    interval = extract_interval(neigh_dict)
                    try:
                        obj = infer_entity(neigh['object'])
                    except ValueError:
                        continue
                    subject = Entity(**adapt_ent_dict(neigh['subject']))
                else:
                    objects = []
                    for x in neigh['objects']:
                        try:
                            objects.append(infer_entity(x['object']))
                        except ValueError:
                            continue
                    # print( f'R.I.P. {triples[-1]}')
                    if len(objects) == 0:
                        continue
                    obj = rand.choice(objects)
                    subject = Entity(**adapt_ent_dict(neigh['subject']))
                    interval = None
                neighbors.append(TimedTriple(subject, relation, obj, interval))
            if len(neighbors) == 0:
                continue
            kept_index.append(i)
            self.close_neighbors.append(neighbors)
            self.edits.append(Edit(triples, actions))
        self._all_neighbors = np.array([y for x in self.close_neighbors for y in x])
        index = rand_np.integers(low=0, high=len(self._all_neighbors), size=(len(self.edits), max_number_neighbors))
        self.random_neighbors = self._all_neighbors[index]
        self.update_scenario = self.update_scenario[kept_index]
        self._raw_data = data
        assert len(self.random_neighbors) == len(self.close_neighbors) == len(self.edits) == len(self.update_scenario)
    
    def __iter__(self) -> Iterator[Edit]:
        return iter(self.edits)