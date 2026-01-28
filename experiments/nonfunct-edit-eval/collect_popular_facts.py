#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from collections import defaultdict
from ke_utils.beamsearch import select_mask_list
from ke_utils.globals import STORAGE_FOLDER
import numpy as np
import pandas as pd
from wikidata_tools.core import Entity, TimedTriple, TimedTripleQuery
from wikidata_tools.wikidata import TempWikidata, WikidataPopularity, WikidataPrepStage, wikidata_is_valid_at
import os.path as osp

def collect_triples(wd : TempWikidata, valid_at=False, presence_of_temporal_distractors=False):
    triples = []
    sub_rel2triple = defaultdict(list)
    wiki_pop = WikidataPopularity(wd.time, wd.mongodb_url)
    wiki_pop.load()
    for tr in wd.find(TimedTripleQuery(valid_at=(valid_at if not presence_of_temporal_distractors else None))):
        tr : TimedTriple
        if type(tr.object) is not Entity:
            continue
        if presence_of_temporal_distractors:
            sub_rel2triple[(tr.subject.id, tr.relation.id)].append(tr)
        else:
            triples.append(tr)
    if presence_of_temporal_distractors:
        triples = []
        for _,v in sub_rel2triple.items():
            present_triple = None
            idx_present = None
            for i, tr in enumerate(v):
                if wikidata_is_valid_at(tr.valid_between.start, tr.valid_between.end, valid_at, present=wd.time_date) == 'valid':
                    present_triple = tr
                    idx_present = i
                    break
            if present_triple is None:
                continue
            
            # Removing triples with no start or no end
            potential_distractor = [tr for (i,tr) in enumerate(v) if i != idx_present 
                                    and tr.valid_between.start is not None
                                    and tr.valid_between.end is not None and
                                    wikidata_is_valid_at(tr.valid_between.start, tr.valid_between.end, valid_at, present=wd.time_date) == 'invalid']
            if len(potential_distractor):
                triples.append(present_triple)
    return triples

def collect_popular_facts(wd : TempWikidata, n : int, valid_at=None, presence_of_temporal_distractors=False) -> pd.DataFrame:
    wiki_pop = WikidataPopularity(wd.time, wd.mongodb_url)
    wiki_pop.load()
    triples = collect_triples(wd, valid_at, presence_of_temporal_distractors)
    
    subject_popularity = np.array(wiki_pop.get_popularity((x.subject for x in triples)), dtype=np.float32)
    object_popularity = np.array(wiki_pop.get_popularity((x.object for x in triples)), dtype=np.float32)

    popularity = np.stack([subject_popularity, object_popularity])
    popularity = np.exp(np.log(popularity).mean(0))

    # Remove NaN values
    mask = ~np.isnan(popularity)
    popularity = popularity[mask]
    triples = select_mask_list(triples, mask)

    # Inject label + description in entities.
    wd.inject_info(triples)
    df = pd.DataFrame(data={
        'triples' : triples,
        'popularity' : popularity
    })
    df = df.sort_values('popularity', ascending=False)
    df = df.iloc[:n]
    return df

df = collect_popular_facts(TempWikidata('20210104', WikidataPrepStage.PREPROCESSED), 50000, valid_at='present')
df.to_pickle(osp.join(STORAGE_FOLDER, 'random_facts.pkl'))