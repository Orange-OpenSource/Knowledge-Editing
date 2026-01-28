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
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import pytest
import torch
from wikidata_tools._wikidata_test import MiniTempWikidata
from wikidata_tools.core import Date, Entity, Relation, Triple
from wikidata_tools.wikidata import InMemoryWikidata, Wikidata, WikidataPrepStage
from know_measure.distractor_find import ApproxIdealDistractorFinder, RandomDistractorFinder, SimilarityDistractorFinder
from know_measure.core import DistKnowMeasure, MeanMetric
from lm_tools.core import LanguageModel, LogProbability
from verb_tools.core import Template, VerbalizeConfig
from verb_tools.options import Tense
from verb_tools.wikifactdiff import WFDVerbVersion, WikiFactDiffVerbalizer


@pytest.fixture
def template_wd_prep():
    # Step 3 : Set the triple to test. The ids of each entity can be found using Wikidata (e.g., Google seach : "Donald Trump Wikidata")
    china = Entity("Q148")
    country = Relation("P530")
    uae = Entity("Q878")

    triple = Triple(china, country, uae)

    wd = MiniTempWikidata(time="20230227", stage=WikidataPrepStage.ALMOST_RAW)
    wd.inject_info([china, uae]) # Add label and description to entities

    wd_prep = MiniTempWikidata(time="20230227", stage=WikidataPrepStage.PREPROCESSED)

    # Step 2 : Initialize a verbalizer
    verbalizer = WikiFactDiffVerbalizer(WFDVerbVersion.V2)

    # Step 4 : Verbalize the triple (first template only)
    template = verbalizer.verbalize(triple, 
                                    config=VerbalizeConfig(verb_tense=Tense.PRESENT, 
                                                           temporal_indicator=None))[0]


    # In Memory version (wikidata preprocessed)
    triples = list(wd_prep)
    entities = tuple(wd_prep.iterate_subjects())
    aliases = wd_prep.get_all_names_of_entity(entities)
    aliases = {entities[i] : aliases[i] for i in range(len(aliases))}
    wd_prep.inject_info(triples)
    wdprepim = InMemoryWikidata(triples, aliases, None, True, time=wd_prep.time, stage=WikidataPrepStage.PREPROCESSED)
    wdprepim._suffix_name = wd_prep._suffix_name

    # In Memory version (wikidata raw)
    triples = list(wd)
    entities = tuple(wd.iterate_subjects())
    aliases = wd.get_all_names_of_entity(entities)
    aliases = {entities[i] : aliases[i] for i in range(len(aliases))}
    wd.inject_info(triples)
    wdim = InMemoryWikidata(triples, aliases, None, True, time=wd.time, stage=WikidataPrepStage.ALMOST_RAW)
    wdim._suffix_name = wd_prep._suffix_name
    # Next line is added to not delete this object after function return
    wdim.DELETE = False

    return template, wd_prep, wdprepim


@pytest.fixture
def lm():
    lm_kwargs = {
        'pretrained_model_name_or_path' : "gpt2",
        "device_map" : "cuda",
        "torch_dtype" : torch.bfloat16
    }
    tok_kwargs = {
        "pretrained_model_name_or_path" : "gpt2"
    }
    lm = LanguageModel.from_pretrained(lm_kwargs, tok_kwargs)
    return lm

def test_general(lm : LanguageModel, template_wd_prep : tuple[Template, MiniTempWikidata, InMemoryWikidata]):
    template, wd_prep, wd_prep_inmem = template_wd_prep
    dist_finders = [
        ApproxIdealDistractorFinder(wd_prep, lm, divergent=True),
        ApproxIdealDistractorFinder(wd_prep, lm, divergent=False),
        SimilarityDistractorFinder(wd_prep),
        SimilarityDistractorFinder(wd_prep, use_temporal_distractors=True),
        RandomDistractorFinder(wd_prep),
    ]

    dist_finders_in_mem = [
        ApproxIdealDistractorFinder(wd_prep_inmem, lm, divergent=True),
        ApproxIdealDistractorFinder(wd_prep_inmem, lm, divergent=False),
        SimilarityDistractorFinder(wd_prep_inmem),
        SimilarityDistractorFinder(wd_prep_inmem, use_temporal_distractors=True),
        RandomDistractorFinder(wd_prep_inmem),
    ]
    

    for dist_finder, dist_finder_in_mem in zip(dist_finders, dist_finders_in_mem):
        for df in (dist_finder, dist_finder_in_mem):
            if df.built():
                df.destroy(confirm=False)
            df.build(confirm=False)
            df.load() # Load necessary files (index, TF-IDF features)
        # The aggregation function
        agg = MeanMetric(np.unique(np.geomspace(1,20,5).astype(int)).tolist())
        # The credibility function
        cred = LogProbability()
        # Finally, the knowledge measure
        know = DistKnowMeasure(agg, dist_finder, cred)
        know_in_mem = DistKnowMeasure(agg, dist_finder_in_mem, cred)

        # Step 6 : Compute the knowledge measure
        measure = know.measure_temp(lm, template)
        measure_in_mem = know_in_mem.measure_temp(lm, template)
        res = np.array(measure.result).astype(float)
        res_in_mem = np.array(measure_in_mem.result).astype(float)
        assert ((res >= 0) | np.isnan(res)).all()
        assert ((res_in_mem >= 0) | np.isnan(res_in_mem)).all()
        if not isinstance(dist_finder, RandomDistractorFinder):
            assert ((res == res_in_mem) | (np.isnan(res) & np.isnan(res_in_mem))).all()
            assert measure.neighbors == measure.neighbors
            assert measure.cred_dist == measure_in_mem.cred_dist
            assert measure.cred_true == measure_in_mem.cred_true
        print(measure)


# def test_subject_alias(lm : LanguageModel, template_wd_prep : Template):
#     template, wd_prep = template_wd_prep
#     dist_finder = RandomDistractorFinder(wd_prep)
    
#     if not dist_finder.built():
#         dist_finder.build(confirm=False)
#     dist_finder.load() # Load necessary files (index, TF-IDF features)
#     # The aggregation function
#     agg = MeanMetric(np.unique(np.geomspace(1,20,5).astype(int)).tolist())
#     # The credibility function
#     cred = LogProbability()
#     # Finally, the knowledge measure
#     know = DistKnowMeasure(agg, dist_finder, cred, use_aliases_subject=True)

#     # Step 6 : Compute the knowledge measure
#     measure = know.measure_temp(lm, template)
#     print(measure)
