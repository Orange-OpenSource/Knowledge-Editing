#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import os
import random
import shutil

from tqdm import tqdm

from know_edit.core import Action, Edit
from wikidata_tools.core import Entity, Literal, TripleComp
from wikifactdiff.diff import WikiFactDiff
from wikidata_tools.wikidata import WikidataPopularity
from .neigh_fact import NeighborFactFinder
from verb_tools.core import VerbalizeConfig
from verb_tools.options import (
    BlankOut,
    DateStyle,
    Order,
    QuantityPrecision,
    QuantityStyle,
)
from verb_tools.wikifactdiff import WikiFactDiffVerbalizer
import os.path as osp
import pyarrow as pa
import pyarrow.parquet as pq


def ent_to_json(ent : Entity) -> dict:
    """Convert an Entity to a JSON-serializable dictionary.

    Args:
        ent (Entity): Entity to convert

    Returns:
        dict: Dictionary with label, description, and optionally ID (if not a Literal)
    """
    res = {
        "label": ent.label,
        "desc": ent.description
    }
    if not isinstance(ent, Literal):
        res['id'] = ent.id
    return res

def update_to_json(update : Edit) -> dict:
    """Convert an Edit (knowledge update) to a JSON-serializable list of dictionaries.

    Args:
        update (Edit): Knowledge edit containing triples and actions

    Returns:
        list[dict]: List of object dictionaries with entity info and decision actions
    """
    l = []
    for tr, ac in update:
        obj = tr.object
        d = ent_to_json(obj)
        d['decision'] = ac.name.lower()
        l.append(d)
    return l


def save_to_huggingface_parquet(wfd: WikiFactDiff, folder_save_path: str) -> None:
    """Export WikiFactDiff knowledge updates to HuggingFace-compatible Parquet format.

    Processes knowledge base updates, generates verbalizations, finds neighboring facts,
    and saves the data in Parquet format suitable for HuggingFace datasets.

    Args:
        wfd (WikiFactDiff): WikiFactDiff instance with knowledge base changes
        folder_save_path (str): Directory path where Parquet files will be saved
    """
    rnd_gen = random.Random(42)
    wikipop = WikidataPopularity(wfd.wd_new.time)
    neigh_dist_finder = NeighborFactFinder(wfd.wd_old, wfd.wd_new)
    verbalizer = WikiFactDiffVerbalizer()
    config = VerbalizeConfig(
        max_num_verbs=5,
        verb_tense=None,
        temporal_indicator=None,
        date_precision=None,
        date_style=DateStyle.MONTH_LETTER_CLASSIC,
        quantity_precision=QuantityPrecision(3),
        quantity_style=QuantityStyle.NUMBERS,
        include_unit=True,
        order=Order.STRAIGHT,
        blank_outs=(BlankOut.OBJECT,),
        ends_with=TripleComp.OBJECT,
    )
    assert wikipop.built(), "%s must be built first!"
    assert neigh_dist_finder.built(), "%s must be built first!"
    updates = list(wfd.iter_updates(print_errors=False, show_progress=True, clean=True))
    subject_pops = wikipop.get_popularity([upd.triples[0].subject for upd in updates])
    sub_ph_new = list(wfd.is_ph_new([upd.triples[0].subject for upd in updates]))
    functional_relations = set(wfd._wd_new_raw.get_temporal_functional_relations())
    updates_json = []
    for upd, pop, ph_new in tqdm(
        sorted(zip(updates, subject_pops, sub_ph_new), key=lambda x: x[1], reverse=True)
    ):
        try:
            upd_js = {}
            sub, rel = upd.triples[0].subject, upd.triples[0].relation
            banned_ent = [tr.object for tr, a in upd if a != Action.STATIC]
            neighbors, distances = neigh_dist_finder.find(
                upd.triples[0], 10, banned_ent
            )
            upd_js["subject"] = ent_to_json(sub)
            upd_js["relation"] = ent_to_json(rel)
            upd_js["subject_is_ph_new"] = ph_new
            upd_js["subject_popularity"] = pop
            upd_js["relation_is_temp_func"] = rel in functional_relations
            upd_js["scenario"] = Edit.get_scenario(upd, ph_new).name.lower()
            upd_js['objects'] = update_to_json(upd)
            # upd_js['is_replace'] = upd_js['scenario'] == 'replace_object'
            verbalizations = [
                x.apply_str(sub.label, "____")
                for x in verbalizer.verbalize(
                    upd.triples[0], config, skip_failed_verbalizations=True
                )
            ]
            if len(verbalizations) == 0:
                continue
            upd_js["update_prompt"] = verbalizations[0]
            upd_js["generalization_prompts"] = verbalizations[1:]
            neigh = []
            for tr, dist in zip(neighbors, distances):
                n_js = {
                    "subject": ent_to_json(tr.subject),
                    "dist": dist,
                    "object": ent_to_json(tr.object),
                }
                n_js["object"]["prompt"] = rnd_gen.choice(
                    verbalizer.verbalize(tr, config, skip_failed_verbalizations=True)
                ).text
                n_js["object"]["validity_period"] = [
                    str(tr.valid_between.start),
                    str(tr.valid_between.end),
                ]
                neigh.append(n_js)
            upd_js["neighborhood"] = neigh
            updates_json.append(upd_js)
        except Exception as e:
            print(e)

    wfd_folder = osp.join(
        folder_save_path, "%s__%s" % (wfd.wd_old.time, wfd.wd_new.time)
    )
    shutil.rmtree(wfd_folder, ignore_errors=True)
    os.makedirs(wfd_folder, exist_ok=True)
    table = pa.Table.from_pylist(updates_json)
    pq.write_table(table, osp.join(wfd_folder, "train.parquet"))
    print("WikiFactDiff parquet file successfully created at %s" % wfd_folder)


####### EXAMPLE : How to save an instance of WikiFactDiff in a parquet file (following the huggingface format in https://huggingface.co/datasets/Orange/WikiFactDiff)
# from ke_utils.globals import STORAGE_FOLDER
# from wikifactdiff.diff import WikiFactDiff
# from wikifactdiff.huggingface_utils import save_to_huggingface_parquet
# from wikidata_tools.wikidata import TempWikidata, WikidataPrepStage
# import os.path as osp

# wd_old = TempWikidata("20210104", WikidataPrepStage.PREPROCESSED)
# wd_new = TempWikidata("20230227", WikidataPrepStage.PREPROCESSED)
# wfd = WikiFactDiff(wd_old, wd_new)
# save_to_huggingface_parquet(wfd, osp.join(STORAGE_FOLDER, "wikifactdiff_instances"))
