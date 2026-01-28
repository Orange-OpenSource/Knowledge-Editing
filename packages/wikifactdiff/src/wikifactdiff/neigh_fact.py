#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import random

from scipy import sparse
from know_edit.core import Action
from ke_utils.glob_core import Blueprint
from wikidata_tools.core import Entity, KnowledgeBase, TimedTriple, Triple, TripleQuery
from .diff import WikiFactDiff
from wikidata_tools.wikidata import TempWikidata
from know_measure.distractor_find import SimilarityDistractorFinder


class FactFinder:
    """A class that, given a fact (triple), finds other facts related to it by some relation (e.g., similarity, orthogonality, opposition)"""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb

    def find(self, triple: Triple, n: int):
        """Find n other triples given a triple

        Args:
            triple (Triple): Reference triple
            n (int): Number of other triples to retrieve
        """
        raise NotImplementedError


class RandomFactFinder(FactFinder):
    """Finds facts by random sampling from the knowledge base."""
    def find(self, triple: Triple, n: int):
        return self.kb.sample_subjects(n)


class Finish(Exception):
    pass


class NeighborFactFinder(FactFinder, Blueprint):
    """Finds neighboring facts using TF-IDF similarity across two knowledge base snapshots.

    Uses SimilarityDistractorFinder to find facts that are semantically similar
    to a given fact, considering both old and new knowledge base versions.
    """
    def __init__(self, kb_old: TempWikidata, kb_new: TempWikidata) -> None:
        super().__init__(kb_old)
        self.kb_spare = kb_new
        self._sim_dist_finder_kb_old = SimilarityDistractorFinder(
            kb_old,
            use_reverse_features=False,
            eps=0,
            use_temporal_distractors=False,
            dist_in_corr_removal=False,
        )
        self._sim_dist_finder_kb_new = SimilarityDistractorFinder(
            kb_new,
            use_reverse_features=False,
            eps=0,
            use_temporal_distractors=False,
            dist_in_corr_removal=False,
        )
        self._wfd = WikiFactDiff(kb_old, kb_new)
        # for x in (
        #     self._wfd,
        #     self._sim_dist_finder_kb_old,
        #     self._sim_dist_finder_kb_new,
        # ):
        #     assert x.built(), "%s must be built first!" % x
        self._loaded = False

    def _build(self) -> None:
        self._sim_dist_finder_kb_old._build()
        self._sim_dist_finder_kb_new._build()
        self._wfd._build()

    def _destroy(self) -> None:
        self._sim_dist_finder_kb_old._destroy()
        self._sim_dist_finder_kb_new._destroy()
        self._wfd._destroy()

    def built(self) -> bool:
        return (
            self._sim_dist_finder_kb_old.built()
            and self._sim_dist_finder_kb_new.built()
            and self._wfd.built()
        )

    def _get_vector(self, id: str):
        vector = self._sim_dist_finder_kb_old._get_vectors(id)
        if vector is None:
            vector = self._sim_dist_finder_kb_new._get_vectors(id)
            vector = self._convert_newvect_to_oldvect(vector)
        return vector

    def _convert_newvect_to_oldvect(self, vector):
        if self._sim_dist_finder_kb_new._vocab is None:
            self._sim_dist_finder_kb_new._load_vocab()
            self._sim_dist_finder_kb_old._load_vocab()
            self._vocab_new_reverse = [
                v
                for v, _ in sorted(
                    self._sim_dist_finder_kb_new._vocab.items(), key=lambda x: x[1]
                )
            ]

        vocab_size = len(self._sim_dist_finder_kb_old._vocab)

        indices = vector.indices
        data = vector.data

        # Create a dictionary with indices as keys and data as values
        non_zero_dict = {}
        for idx, value in zip(indices, data):
            rel_id = self._vocab_new_reverse[idx]
            idx_in_old = self._sim_dist_finder_kb_old._vocab.get(rel_id)
            if idx_in_old is not None:
                non_zero_dict[idx_in_old] = value

        # Create a 1xn CSR sparse matrix with all elements initialized to zero
        # For a 1xn matrix, data and indices are empty, and indptr is [0, 0]
        indices = list(non_zero_dict.keys())
        data = list(non_zero_dict.values())
        # Since it's a 1xn matrix, the indptr array will always start with 0 and end with the number of non-zero elements
        indptr = [0, len(data)]

        # Initialize the CSR matrix
        vector_res = sparse.csr_matrix((data, indices, indptr), shape=(1, vocab_size))
        return vector_res

    def find(
        self, triple: Triple, n: int, banned_ent: list[Entity] = []
    ) -> tuple[list[TimedTriple], list[float]]:
        if not self._loaded:
            self._sim_dist_finder_kb_new.load()
            self._sim_dist_finder_kb_old.load()
            self._loaded = True
        vector = self._get_vector(triple.subject.id)
        if vector is None:
            return [], []
        types = self._sim_dist_finder_kb_old.kb_raw.get_all_types_of_entity(triple.subject)[0]
        neighbor_entities, distances = self._sim_dist_finder_kb_old._get_nearest(
            vector, k=n * 50, types=[x.id for x in types]
        )
        neighbor_entities = [Entity(x) for x in neighbor_entities]
        to_remove = set(
            i
            for i in range(len(neighbor_entities))
            if neighbor_entities[i] == triple.subject
            or neighbor_entities[i] in banned_ent
        )
        neighbor_entities = [
            x for i, x in enumerate(neighbor_entities) if i not in to_remove
        ]
        distances = [x for i, x in enumerate(distances) if i not in to_remove]

        step = 50
        result = []
        dists = []
        try:
            for i in range(0, len(neighbor_entities), step):
                ents = neighbor_entities[i : i + step]
                ds = distances[i : i + step]

                # Remove entities with no labels
                idx = [i for i, x in enumerate(ents) if x._label is not None]
                ents = [ents[i] for i in idx]
                ds = [ds[i] for i in idx]

                for ent, d in zip(ents, ds):
                    ent_rel_triples = list(
                        self.kb.find(TripleQuery(ent, triple.relation))
                    )
                    if len(ent_rel_triples) == 0:
                        continue
                    # Filter facts that changed between the old and new wikidata
                    ent_rel_triples_changed = set(
                        tr
                        for tr, a in self._wfd.find(
                            TripleQuery.from_triple(ent_rel_triples)
                        )
                        if a != Action.STATIC
                    )
                    ent_rel_triples = [
                        x for x in ent_rel_triples if x not in ent_rel_triples_changed
                    ]
                    if len(ent_rel_triples) == 0:
                        continue
                    result.append(random.choice(ent_rel_triples))
                    dists.append(float(d))
                    if len(result) >= n:
                        raise Finish
        except Finish:
            pass
        self.kb.inject_info(result)
        return result, dists
