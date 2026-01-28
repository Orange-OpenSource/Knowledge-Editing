#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from __future__ import annotations
from collections import abc, defaultdict
import itertools
import os
import pickle
import shutil
import time
from typing import Any, Iterable
import warnings

from divergent_beamsearch import divergent_beamsearch
from divergent_beamsearch.algorithm import divergent_logprob
from lm_tools.utils import get_span_tokens
import numpy as np
import scipy
import torch
import tqdm
from lm_tools.core import LanguageModel, LogProbability
from ke_utils.beamsearch import (
    MultiChoicesLimiter,
    TokenLimiter,
    TokenLimitersCombinator,
    beam_search,
)
import torch.nn.functional as F
from ke_utils.general import (
    TimeItContextManager,
    convert_defaultdict_to_dict,
    dotdict,
    dump_json,
    flatten,
    func2dict,
    is_subseq,
    load_json,
    logsumexp_by_group,
    read_list,
    sample_from_list_of_collections,
    save_list,
    topk_with_indices,
    uniquifier,
)
from ke_utils.glob_core import Blueprint, Mongoable, SameType
from ke_utils.globals import STORAGE_FOLDER
from wikidata_tools.core import (
    Date,
    Entity,
    Literal,
    TimedTriple,
    TimedTripleQuery,
    Triple,
    TripleQuery,
)
from wikidata_tools.wikidata import (
    INSTANCE_OF_RELATION,
    SUBCLASS_OF_RELATION,
    TempWikidata,
    WikidataPrepStage,
    WikidataTypeSearchEngine,
    wikidata_is_valid_at,
)
from .core import ObjectDistractorFinder
import os.path as osp
from sklearn.feature_extraction.text import TfidfVectorizer

from verb_tools.core import Template


class RandomDistractorFinder(ObjectDistractorFinder, Blueprint):
    """Find distractors by random sampling from entities of the same type.

    This finder randomly samples entities that share the same type as the target object.
    """
    def __init__(self, kb: TempWikidata, pure=False) -> None:
        super().__init__(kb)
        self.wtse: WikidataTypeSearchEngine = WikidataTypeSearchEngine(self.kb)
        self.kb_raw = TempWikidata(kb.time, WikidataPrepStage.ALMOST_RAW)
        self.pure = pure

    def load(self) -> None:
        self.wtse.load()
        self.entity2types = func2dict(self.wtse.get_all_types_of_entity)

    def find(
        self,
        triple: Triple,
        t: Date,
        n: int,
        keep_other_correct_objects=False,
        **kwargs,
    ) -> Iterable[Entity]:
        # Filter entities
        if not keep_other_correct_objects:
            to_filter = set(
                x.object
                for x in self.kb.find(
                    TimedTripleQuery(triple.subject, triple.relation, None, valid_at=t)
                )
            )
        else:
            to_filter = set()
        all_labels = self.kb_raw.get_all_names_of_entity([triple.object])[0]
        to_filter.update(
            y for x in self.kb.find_from_label(all_labels).values() for y in x
        )

        n += len(to_filter)
        object_types = self.get_types(triple.object)
        assert len(object_types) > 0, "No types found for Entity '%s'" % triple.object
        if not self.pure:
            sets = [self.wtse.get_all_entities_of_type(ty) for ty in object_types]
            size = sum(len(x) for x in sets)
            distractors = sample_from_list_of_collections(sets, min(n, size))
        else:
            distractors = self.kb.sample_subjects(n, contains_label=True)
        self.kb.inject_info(distractors)

        return dotdict(
            distractors=uniquifier(x for x in distractors if x not in to_filter)[:n]
        )

    def _build(self) -> None:
        self.wtse._build()

    def _destroy(self) -> None:
        self.wtse._destroy()

    def built(self) -> bool:
        return self.wtse.built()


def _identity(x):
    return x


class Distractor(Entity):
    """An Entity that serves as a distractor, optionally marked as temporal.

    Extends Entity to track whether this distractor is temporal (time-based) or not.
    """
    def __init__(self, ent: Entity, is_temp: bool = False) -> None:
        super().__init__(ent.id, ent._label, ent._description)
        self.is_temp = is_temp

    def _to_json(self) -> dict | list:
        d = dict(ent=Entity(self.id, self.label, self.description))
        d["is_temp"] = self.is_temp
        return d
    
    def to_entity(self) -> Entity:
        return Entity(self.id, self._label, self._description)


class SimilarityDistractorFinder(ObjectDistractorFinder, Blueprint, Mongoable):
    """Find distractors using TF-IDF similarity and approximate nearest neighbor search.

    This finder uses TF-IDF vectorization of entity features and HNSW indexing to find
    distractors that are semantically similar to the target object based on their
    knowledge base properties.
    """
    existing_instances = {}
    _LOAD_ATTRIBUTES = [
        "_index",
        "_ent_ids",
        "_features_sparse",
        "_vocab",
        "_entities_in_index_name2idx",
        "_type2ents",
        "entity2types",
        "_type2len",
    ]

    def __init__(
        self,
        kb : TempWikidata,
        use_reverse_features: bool = False,
        eps: float = 0,
        use_temporal_distractors=False,
        dist_in_corr_removal=False,
    ) -> None:
        kb_raw = kb.change_stage(WikidataPrepStage.ALMOST_RAW)
        super().__init__(kb_raw)
        self.kb_retrieve_subject = kb.change_stage(WikidataPrepStage.PREPROCESSED)
        self.kb_raw = kb_raw
        self.kb: TempWikidata
        for kb in self.kb_retrieve_subject, self.kb:
            if isinstance(kb, Blueprint):
                assert kb.built(), "%s needs to be built first!" % kb
        self.use_reverse_features = use_reverse_features

        folder_name = "wikidata__" + self.kb.time + "__" + str(self.kb.stage.name) + self.kb._suffix_name
        self._save_folder = osp.join(
            STORAGE_FOLDER,
            "alternative_finders",
            "sim_alt_finder__%s__rev_feat=%s" % (folder_name, use_reverse_features),
        )
        self._index = None
        self._ent_ids = None
        self._features_sparse = None
        self._vocab = None
        self._entities_in_index_name2idx = None
        self._type2ents = None
        self.eps = eps
        self.use_temporal_distractors = use_temporal_distractors
        self.dist_in_corr_removal = dist_in_corr_removal
        self.time = kb.time

    def infos(self) -> dict:
        d = super().infos()
        d.update(
            use_reverse_features=self.use_reverse_features,
            eps=self.eps,
            use_temporal_distractors=self.use_temporal_distractors,
            dist_in_corr_removal=self.dist_in_corr_removal,
        )
        return d

    def _build(self) -> None:
        import nmslib
        # assert sys.version + '.' + sys.version_info >= "3.7", "%s build process is only available for >=3.7 python versions" % self.__class__.__name__

        # Code scrapped from old codebase : src/_old_codebase/build/find_neighbors/scripts/index_tfidf_entities.py

        shutil.rmtree(self._save_folder, ignore_errors=True)
        os.makedirs(self._save_folder, exist_ok=False)

        print(
            "Collecting entity bag-of-words (relation-object couples, relations, and objects)..."
        )
        print("From %s" % self.kb)
        ent2bow = defaultdict(set)

        class Subjects:
            def __init__(self, it: Iterable, progress_bar: tqdm.tqdm) -> None:
                self.it = it
                self.progress_bar = progress_bar

            def __iter__(self):
                for x in self.it:
                    yield x
                    self.progress_bar.update()

        progress = tqdm.tqdm(
            total=self.kb_retrieve_subject.number_of_subjects(),
        )
        subjects = Subjects(
            self.kb_retrieve_subject.iterate_subjects(spawn_process=True), progress
        )

        type2ents = defaultdict(list)

        for triple in self.kb.find(TripleQuery(subject=subjects)):
            triple: Triple
            if isinstance(triple.object, Literal):
                continue
            ent2bow[triple.subject.id].update(
                str(x)
                for x in (
                    triple.subject.id,
                    triple.relation.id,
                    triple.object.id,
                    "%s_%s" % (triple.relation.id, triple.object.id),
                )
            )
            if self.use_reverse_features:
                ent2bow[triple.object.id].update(
                    str(x)
                    for x in (
                        triple.subject.id,
                        triple.relation.id,
                        triple.object.id,
                        "%s_%s" % (triple.subject.id, triple.relation.id),
                    )
                )
            if triple.relation in [INSTANCE_OF_RELATION, SUBCLASS_OF_RELATION]:
                type2ents[triple.object.id].append(triple.subject.id)
        tfidf = TfidfVectorizer(analyzer=_identity, norm=None)

        ent_all_ids, ent_all_vectors = tuple(zip(*ent2bow.items()))

        print("Building TF-IDF vectors...")
        features_sparses = tfidf.fit_transform(ent_all_vectors)
        print("TF-IDF Matrix Shape : %s" % str(features_sparses.shape))
        dump_json(
            osp.join(self._save_folder, "tfidf_vectorizer.json"), tfidf.vocabulary_
        )

        save_list(ent_all_ids, osp.join(self._save_folder, "ent_ids.txt"))
        entid2idx = {x: i for i, x in enumerate(ent_all_ids)}
        scipy.sparse.save_npz(
            osp.join(self._save_folder, "features_sparses.npz"), features_sparses
        )
        print("Index creation...")
        for ent_type, ent_ids in tqdm.tqdm(
            type2ents.items(), "Indexing entities by type", total=len(type2ents)
        ):
            ent_indices = [entid2idx[id_] for id_ in ent_ids]
            # Initialize NMSLib index
            index = nmslib.init(
                method="hnsw",
                space="cosinesimil_sparse",
                data_type=nmslib.DataType.SPARSE_VECTOR,
            )

            # Add data points to the index
            index.addDataPointBatch(features_sparses[ent_indices])

            # Create the index
            index.createIndex({"post": 2}, print_progress=True)
            index.saveIndex(
                osp.join(self._save_folder, "index__%s.bin" % ent_type), save_data=True
            )
            print()
        print("Finished.")

        with open(osp.join(self._save_folder, "type2ents.pkl"), "wb") as f:
            pickle.dump(type2ents, f)

    def _destroy(self) -> None:
        shutil.rmtree(self._save_folder, ignore_errors=True)

    def built(self) -> bool:
        for to_check in ("type2ents.pkl", "ent_ids.txt", "features_sparses.npz"):
            if not osp.exists(osp.join(self._save_folder, to_check)):
                return False
        return True

    def load(self) -> None:
        attrs = SimilarityDistractorFinder._get_sim_dist_finder_if_exists(
            self.kb.time, self.use_reverse_features
        )
        if attrs is not None:
            print(
                "Getting index and co. from another instance of %s..."
                % self.__class__.__name__
            )
            for k, v in attrs.items():
                setattr(self, k, v)
        else:
            self._load_index()

    def _load_vocab(self):
        print("Loading Vocabulary...")
        instance = SimilarityDistractorFinder._get_sim_dist_finder_if_exists(
            self.kb.time, self.use_reverse_features, True
        )
        instance._vocab = load_json(
            osp.join(self._save_folder, "tfidf_vectorizer.json")
        )
        self._vocab = instance._vocab

    def _load_index(self):
        import nmslib
        if not self.built():
            raise Exception(
                'Error : Index does not exist ("%s" folder does not exist or is incomplete).\nCall the setup() function to create it.'
                % self._save_folder
            )

        self._index = {}
        filenames = os.listdir(self._save_folder)
        for filename in tqdm.tqdm(filenames, "Loading Index", total=len(filenames)):
            if not filename.startswith("index__") or not filename.endswith(".bin"):
                continue
            type = filename[len("index__") : -4]
            index = nmslib.init(
                method="hnsw",
                space="cosinesimil_sparse",
                data_type=nmslib.DataType.SPARSE_VECTOR,
            )
            index.loadIndex(osp.join(self._save_folder, filename), load_data=True)
            index.setQueryTimeParams({"efSearch": 2000})
            self._index[type] = index

        print("Loading entity names...")
        self._ent_ids = read_list(osp.join(self._save_folder, "ent_ids.txt"))
        self._entities_in_index_name2idx = {k: i for i, k in enumerate(self._ent_ids)}

        print("Loading TF-IDF sparse matrix...")
        self._features_sparse = scipy.sparse.load_npz(
            osp.join(self._save_folder, "features_sparses.npz")
        )

        print("Load Type to Entities dictionary...")
        with open(osp.join(self._save_folder, "type2ents.pkl"), "rb") as f:
            self._type2ents = pickle.load(f)
        self.entity2types = defaultdict(list)
        for type, entities in self._type2ents.items():
            for entity in entities:
                self.entity2types[entity].append(type)

        self._type2len = [(x, len(y)) for x, y in self._type2ents.items()]
        self._type2len = sorted(self._type2len, key=lambda x: x[1], reverse=True)


        entity2types = self.entity2types
        def get_types(entity: Entity) -> list[Entity]:
            l = entity2types.get(entity.id, [])
            return [Entity(x) for x in l]
        self.entity2types = func2dict(get_types)
        

        # Save in existing instances
        SimilarityDistractorFinder.existing_instances[
            (self.kb.time, self.use_reverse_features)
        ] = self

        print("Finished Loading!")

    def _get_vectors(
        self, ids: str | Iterable[str], print_warning=False
    ) -> np.ndarray | list[np.ndarray]:
        if is_single := isinstance(ids, str):
            ids = [ids]
        vectors = []
        for ent_id in ids:
            idx = self._entities_in_index_name2idx.get(ent_id, None)
            if idx is None:
                if print_warning:
                    print("WARNING : %s ID not found in the index" % ent_id)
                return None
            vector = self._features_sparse[idx]
            vectors.append(vector)
        if is_single:
            return vectors[0]
        return vectors

    def _get_nearest(self, emb_vector: np.ndarray, types: list[str], k=10):
        if len(types) == 0:
            return [], []
        all_ids, all_distances, all_types = [], [], []
        for t in types:
            ids, distances = self._index[t].knnQueryBatch(emb_vector, k=k)[0]
            all_ids.append(ids)
            all_distances.append(distances)
            all_types.append(np.full((len(ids),), t))
        all_ids = np.concatenate(all_ids)
        all_distances = np.concatenate(all_distances)
        all_types = np.concatenate(all_types)
        all_entity_ids = np.array(
            [self._type2ents[t][i] for i, t in zip(all_ids, all_types)]
        )

        _, unique_indices = np.unique(all_entity_ids, return_index=True, axis=0)
        all_entity_ids, all_distances = (
            all_entity_ids[unique_indices],
            all_distances[unique_indices],
        )
        _, nearest_indices = topk_with_indices(-all_distances, k)

        nearest_entity_ids, nearest_distances = (
            all_entity_ids[nearest_indices],
            all_distances[nearest_indices],
        )
        return nearest_entity_ids, nearest_distances

    def get_valid_triples_idx(self, triples):
        valid_ids = []
        for i, triple in enumerate(triples):
            idx = self._entities_in_index_name2idx.get(triple.object.id, None)
            if idx is not None:
                valid_ids.append(i)
        return np.array(valid_ids)

    def find(
        self,
        triple: Triple,
        t: Date,
        n: int,
        keep_other_correct_objects=False,
        **kwargs,
    ) -> Iterable[Entity]:
        """Find n distractors for the given triple, at time t.

        Given a triple (s,r,o), all the triples constructed using the retrieved distractors noted (s,r,d)
        are not valid at time t in the current knowledge base.

        Args:
            triple (Triple): Fact to find distractors for
            t (Date): Reference time. If t == "present", t is interpreted as equal to the present time of the current knowledge base (self.kb.time_date)
            n (int): Number of distractors to retrieve

        Returns:
            Iterable[Entity]: Iterator of Distractors (Entities)
        """
        assert self._index is not None, (
            "This object was not loaded. Please call the %s.load() function first"
            % self.__class__.__name__
        )

        if self.eps != 0 and self._vocab is None:
            print("Loading vocabulary to compute neighbors for eps != 0...")
            self._load_vocab()

        vector = self._get_vectors(triple.object.id)
        if self.eps != 0:
            to_enhance = [
                triple.subject.id,
                triple.relation.id,
                triple.object.id,
                "%s_%s" % (triple.subject.id, triple.relation.id),
            ]
            for enh in to_enhance:
                idx = self._vocab.get(enh, None)
                if idx is not None:
                    vector[0, idx] += self.eps
        if not keep_other_correct_objects:
            to_filter = set(
                x.object
                for x in self.kb.find(
                    TimedTripleQuery(triple.subject, triple.relation, None, valid_at=t)
                )
            )
        else:
            to_filter = set()
        all_labels = self.kb_raw.get_all_names_of_entity([triple.object])[0]
        to_filter.update(
            y for x in self.kb.find_from_label(all_labels).values() for y in x
        )
        n_nearest = n + len(to_filter)
        if self.dist_in_corr_removal:
            n_nearest += n_nearest // 2

        types = [t.id for t in self.get_types(triple.object)]
        assert len(types), "No types found for Entity '%s'" % triple.object
        neighbor_ids, _ = self._get_nearest(vector, k=n_nearest, types=types)

        temporal_dist = []
        if self.use_temporal_distractors:
            # Retrieve temporal distractors and put closest to t first
            temporal_triples: list[TimedTriple] = list(
                x
                for x in self.kb.find(
                    TimedTripleQuery(triple.subject, triple.relation, None, None)
                )
            )
            if t == "present":
                t_ = self.kb.time_date
            else:
                t_ = t
            temporal_dist = [
                (x.object, x.valid_between.midpoint())
                for x in temporal_triples
                if not x.valid_between.is_point()
                and wikidata_is_valid_at(
                    x.valid_between.start,
                    x.valid_between.end,
                    t_,
                    present=self.kb.time_date,
                )
                == "invalid"
            ]
            ref = t_.level_completion("mean").id
            dist_period = [
                (obj, np.abs(ref - mid.id))
                for obj, mid in temporal_dist
                if mid is not None
            ]
            temporal_dist = [obj for obj, mid in temporal_dist if mid is None]
            if len(dist_period):
                dist_period, _ = list(zip(*sorted(dist_period, key=lambda x: x[1])))
                dist_period = list(dist_period)
            else:
                dist_period = []
            temporal_dist = dist_period + temporal_dist
            temporal_dist = [Distractor(x, True) for x in temporal_dist]

        neighbors = temporal_dist + [
            Distractor(Entity(x), False)
            for x in neighbor_ids
        ]
        neighbors[:] = [x for x in neighbors if x.to_entity() not in to_filter]
        if self.use_temporal_distractors:
            neighbors = uniquifier(neighbors)
        self.kb.inject_info(neighbors)

        if self.dist_in_corr_removal:
            neighbors_labels = [neigh.label.strip().split(" ") for neigh in neighbors]
            label = triple.object.label.strip().split(" ")
            neighbors = [
                neigh
                for i, neigh in enumerate(neighbors)
                if not is_subseq(neighbors_labels[i], label)
                and not is_subseq(label, neighbors_labels[i])
            ]
        return dotdict(distractors=neighbors[:n])

    def find_from_template(
        self, template: Template, n: int, keep_other_correct_objects=False, **kwargs
    ) -> Iterable[Entity]:
        return self.find(template.triple, template.time, n, keep_other_correct_objects)

    @staticmethod
    def _get_sim_dist_finder_if_exists(
        time: str, use_reverse_features: bool, get_instance=False
    ) -> dict | SimilarityDistractorFinder:
        instance = SimilarityDistractorFinder.existing_instances.get(
            (time, use_reverse_features)
        )
        if get_instance:
            return instance
        if instance is None:
            return None
        attrs = {}
        for attr in SimilarityDistractorFinder._LOAD_ATTRIBUTES:
            attrs[attr] = getattr(instance, attr)
        return attrs

    def _to_json(self) -> dict | list:
        return dict(
            time=self.time,
            use_reverse_features=self.use_reverse_features,
            eps=self.eps,
            use_temporal_distractors=self.use_temporal_distractors,
        )

    @classmethod
    def _from_json(cls: type[SameType], d: dict | list) -> SameType:
        return cls(**d)

    def _identifier(self) -> Any:
        return self._to_json()

class TokenLimitersCombinatorBridge:
    """Bridge adapter for TokenLimitersCombinator to work with divergent beam search.

    Provides a compatible interface between TokenLimitersCombinator and the
    divergent beam search algorithm by adapting method names and signatures.
    """
    def __init__(self, combinator : TokenLimitersCombinator):
        self.combinator = combinator

    @property
    def finished(self):
        return self.combinator.finished

    def step(self, token):
        self.combinator.step(token)

    def next(self):
        return self.combinator.authorized_tokens()

    def copy(self):
        return TokenLimitersCombinatorBridge(self.combinator.copy())


_approx_ideal_finders_loaded = {}

class ApproxIdealDistractorFinder(ObjectDistractorFinder, Blueprint):
    """Find distractors using beam search to identify entities that are most plausible according to a language model.

    This finder uses constrained beam search to generate entity labels
    that maximize the language model's probability, while constraining generation to valid
    entity labels in the knowledge base.
    """
    _SAVE_FOLDER_PATH = osp.join(STORAGE_FOLDER, "ApproxIdealDistractorFinder_data")
    _DEBUG = False

    def __init__(
        self,
        kb: TempWikidata,
        lm: LanguageModel,
        end_sentence_with="",
        divergent=True,
        use_kb_for_type_retrieval=False,
        additional_entity2types=None
    ) -> None:
        super().__init__(kb, use_kb_for_type_retrieval, additional_entity2types)
        self.lm = lm
        self.type2label2entity: dict[str, list[Entity]] = None
        self.max_length_entity = 100
        self.type2token_limiter: dict[Entity, TokenLimiter] = None
        kb_raw = self.kb.change_stage(WikidataPrepStage.ALMOST_RAW)
        self.kb_raw = kb_raw
        self.end_sentence_with = end_sentence_with
        self.divergent = divergent
        if self.divergent:
            warnings.warn("consider_eos_token_for_logprob_compute parameter in DistKnowMeasure has no effect when divergent=True")

    @property
    def _save_path(self):
        folder_name = "wikidata__" + self.kb.time + "__" + str(self.kb.stage.name) + self.kb._suffix_name
        return osp.join(self._SAVE_FOLDER_PATH, folder_name)
    
    def infos(self):
        d = super().infos()
        d['distractor_finder_info'] = {
            'divergent': self.divergent
        }
        return d

    def _generate_data(self) -> dict:

        # Build entity2types
        entity2types = defaultdict(list)
        progress_bar = tqdm.tqdm(
            desc="Iterate through all 'instance of' triples",
            total=self.kb.number_of_subjects(),
        )
        last_visited_subject = None
        entities = []
        for triple in self.kb.find(
            TripleQuery(relation=[INSTANCE_OF_RELATION, SUBCLASS_OF_RELATION])
        ):
            sub = triple.subject
            if last_visited_subject != sub:
                entities.append(sub)
                last_visited_subject = sub
                progress_bar.update()
            entity2types[sub].append(triple.object)

        progress_bar.close()

        type2label2entity = defaultdict(lambda: defaultdict(list))
        all_names = self.kb_raw.get_all_names_of_entity(entities, show_progress=True)
        for ent, labels in zip(
            tqdm.tqdm(entities, "Build type2label2entity"),
            all_names,
        ):
            types = entity2types[ent]
            for label in labels:
                for type in types:
                    type2label2entity[type][label].append(ent)
                # type2label2entity[None][label].append(ent)
        type2label2entity = convert_defaultdict_to_dict(type2label2entity)
        entity2types = dict(entity2types)

        return type2label2entity, entity2types

    @property
    def _save_path_type2label2ent(self):
        return osp.join(self._save_path, "type2label2ent.pkl")
    
    @property
    def _save_path_tokens(self):
        return osp.join(self._save_path, "tokens__%s.pkl" % self.lm.tok_name.replace('/', '_'))

    @property
    def _save_path_ent2type(self):
        return osp.join(self._save_path, "ent2type.pkl")

    @property
    def _save_path_parser(self):
        return osp.join(self._save_path, "parser.pkl")

    def _build(self) -> None:
        print("Building %s..." % self.__class__.__name__)
        # Remove entities with no label
        with TimeItContextManager("Generating label2ent"):
            label2ent, type2ents = self._generate_data()
        os.makedirs(self._save_path, exist_ok=True)
        with open(self._save_path_type2label2ent, "wb") as file:
            pickle.dump(label2ent, file, pickle.DEFAULT_PROTOCOL)

        with open(self._save_path_ent2type, "wb") as file:
            pickle.dump(type2ents, file, pickle.DEFAULT_PROTOCOL)
        print("Building finished.")

    def load(self) -> None:
        print("Loading %s..." % self.__class__.__name__)
        cache = _approx_ideal_finders_loaded.get((self.kb, self.lm))
        if cache is not None:
            print('Cache found!')
            self.type2label2entity = cache.type2label2entity
            self.entity2types = cache.entity2types
            self.type2token_limiter = cache.type2token_limiter
            print('Cache successfully loaded!')

        t1 = time.time()
        if not self.built():
            raise Exception("Build this object first before loading it!")
        with TimeItContextManager("Load label2entity"):
            with open(self._save_path_type2label2ent, "rb") as f:
                self.type2label2entity = pickle.load(f)
        with TimeItContextManager("Load type2entity"):
            with open(self._save_path_ent2type, "rb") as f:
                self.entity2types = pickle.load(f)
        if osp.exists(self._save_path_tokens):
            with TimeItContextManager("Loading type2tokens from cache"):
                with open(self._save_path_tokens, "rb") as f:
                    type2tokens = pickle.load(f)
        else:
            with TimeItContextManager("Tokenize all labels"):
                # Tokenize entities labels
                type2tokens = {}
                tok = self.lm.hf_tokenizer
                print("Is tokenizer fast: %s" % tok.is_fast)
                self.type2label2entity.pop(None, None)
                for type, label2ent in tqdm.tqdm(self.type2label2entity.items(), "Tokenization"):
                    # Remove entities with no label
                    label2ent.pop(None, None)
                    list_labels = label2ent.keys()
                    if self._DEBUG:
                        list_labels = list(list_labels)
                    poss = [
                        "".join(x) for x in itertools.product([" "], list_labels)
                    ]
                    tokens = tok(poss, add_special_tokens=False).input_ids
                    type2tokens[type] = tokens
                print('Saving type2tokens for future use..')
                with open(self._save_path_tokens, "wb") as f:
                    pickle.dump(type2tokens, f)
        with TimeItContextManager("Build parser for each type"):
            # Build parser
            type2token_limiter = {}
            all_tokens = []
            for type, tokens in tqdm.tqdm(type2tokens.items(), "Building parsers"):
                parser = MultiChoicesLimiter(tokens, self.lm.hf_tokenizer.eos_token_id)
                type2token_limiter[type] = parser
                all_tokens.extend(tokens)
            else:
                # For entities with no type: Include everything
                print('Build parser for None type (contains everything)')
                parser = MultiChoicesLimiter(
                    all_tokens, self.lm.hf_tokenizer.eos_token_id
                )
                type2token_limiter[None] = parser
        self.type2token_limiter = type2token_limiter

        print("Loading finished. %.2fsec" % (time.time() - t1))
        _approx_ideal_finders_loaded[(self.kb, self.lm)] = self

    def _destroy(self) -> None:
        shutil.rmtree(self._save_path, ignore_errors=True)

    def built(self) -> bool:
        return osp.exists(self._save_path_type2label2ent)

    def find(self, triple: Triple, t: Date, n: int) -> Iterable[Entity]:
        raise NotImplementedError

    def find_from_template(
        self,
        template: Template,
        n: int,
        keep_other_correct_objects=False,
        consider_eos_token_for_logprob_compute=True,
        batch_size=32,
        additional_distractors: list[Entity] | None = None,
        additional_correct_objects: list[Entity] | None = None
    ) -> Iterable[Entity]:
        if self.type2token_limiter is None:
            self.load()
        prompt = template.apply_str(template.subject.label, "").rstrip(" ")
        inputs = self.lm.hf_tokenizer(
            [prompt],
            return_tensors="pt",
            add_special_tokens=False,
            return_token_type_ids=False,
            padding=False,
        ).to(self.lm.device)
        triple = template.triple

        if additional_correct_objects is None:
            additional_correct_objects = []

        if additional_distractors is None:
            additional_distractors = []

        if not keep_other_correct_objects:
            to_filter = set(
                x.object
                for x in self.kb.find(
                    TimedTripleQuery(
                        triple.subject, triple.relation, None, valid_at=template.time
                    )
                )
            )
            to_filter.update(additional_correct_objects)
        else:
            to_filter = set()
        all_labels = self.kb_raw.get_all_names_of_entity([triple.object] + additional_correct_objects)
        to_filter.update(
            y for x in self.kb.find_from_label(flatten(all_labels)).values() for y in x
        )

        types = self.get_types(template.triple.object)
        assert len(types), "No types found for Entity '%s'" % template.triple.object

        # UNION operator between token limiter of each type of the object.
        candidate_prompts_true = [
            template.apply_str(triple.subject.label, x)
            + self.end_sentence_with
            for x in all_labels[0]
        ]
        compute_on_true = [
            " " + c + self.end_sentence_with
            for c in all_labels[0]
        ]
        _, _, compute_on_true_tokens = find_start(candidate_prompts_true, compute_on_true, self.lm.hf_tokenizer)
        token_limiter = TokenLimitersCombinator(
            [self.type2token_limiter[ty] for ty in types if ty in self.type2token_limiter] + [MultiChoicesLimiter(compute_on_true_tokens, self.lm.hf_tokenizer.eos_token_id)]
        )
        nf = len(to_filter)
        if not self.divergent:
            best_sequences, _ = beam_search(
                self.lm.hf_model,
                inputs.input_ids,
                beam_width=n + 1 + nf,
                max_new_tokens=self.max_length_entity,
                token_limiter=token_limiter,
                eos_token_id=self.lm.hf_tokenizer.eos_token_id,
                batch_size=batch_size
            )
        else:
            token_limiter_bridge = TokenLimitersCombinatorBridge(token_limiter)
            _, best_sequences = divergent_beamsearch(
                inputs.input_ids,
                self.lm.hf_model,
                beam_size=n + 1 + nf,
                max_length=self.max_length_entity,
                parser=token_limiter_bridge,
                pad_token_id=self.lm.hf_tokenizer.eos_token_id,
                end_symb=self.lm.hf_tokenizer.eos_token_id,
                batch_size=batch_size
            )

        # Remove initial space at the start to get entities labels
        def find_ent(ent_label: str):
            entities = []
            for t in types:
                label2entity = self.type2label2entity.get(t)
                if label2entity is None:
                    continue
                entities.extend(label2entity.get(ent_label, []))
            # ent = [
            #     y for t in types for y in self.type2label2entity[t].get(ent_label, []) if t in self.type2label2entity
            # ]
            return entities

        s = slice(
            1,
            None if len(self.end_sentence_with) == 0 else -len(self.end_sentence_with),
        )
        entities_generated = [
            self.lm.hf_tokenizer.decode(sequence, skip_special_tokens=True)[s]
            for sequence in best_sequences
        ]
        candidate_entities = [find_ent(ent) for ent in entities_generated]
        candidate_entities = [ent for ent in candidate_entities if len(ent)]

        # Find best candidate
        candidate_entities_flatten = set(y for x in candidate_entities for y in x if y not in to_filter)
        candidate_entities_flatten.update(additional_distractors)
        candidate_entities_flatten = np.array(
            list(candidate_entities_flatten)
        )
        candidate_all_labels = self.kb.get_all_names_of_entity(
            candidate_entities_flatten
        )
        candidate_entities_flatten_all_labels = np.array(
            [y for x in candidate_all_labels for y in x]
        )
        num_candidate_entities = torch.tensor(
            [len(all_labels[0])] + [len(x) for x in candidate_all_labels], dtype=torch.long
        )
        eos_tok = (
            self.lm.hf_tokenizer.eos_token
            if consider_eos_token_for_logprob_compute
            else ""
        )
        candidate_prompts = [
            template.apply_str(triple.subject.label, x)
            + self.end_sentence_with
            for x in candidate_entities_flatten_all_labels
        ]
        compute_on = [
            " " + c + self.end_sentence_with
            for c in candidate_entities_flatten_all_labels
        ]
        with torch.no_grad():
            if not self.divergent:
                candidate_prompts[:] = [x + eos_tok for x in candidate_prompts]
                compute_on[:] = [x + eos_tok for x in compute_on]
                candidate_prompts_true[:] = [x + eos_tok for x in candidate_prompts_true]
                compute_on_true[:] = [x + eos_tok for x in compute_on_true]
                creds = (
                    self.lm.credibility_text(
                        candidate_prompts_true + candidate_prompts, LogProbability(), compute_on_true + compute_on, batch_size=32
                    )
                    .cpu()
                    .float()
                )
            else:
                creds = credibility_divergent(self.lm, candidate_prompts_true + candidate_prompts, 
                                              compute_on_true + compute_on, token_limiter_bridge, 
                                              batch_size=batch_size).cpu().float()
        creds_all = logsumexp_by_group(creds, num_candidate_entities).numpy()
        # assert max(creds_all) >= max(creds), "The highest distractor logprob should be higher than creds which contains the highest dist logprob + other probabilities"

        cred_true, creds_dist = creds_all[0], creds_all[1:]
        if len(creds_dist):
            idx = np.argsort(-creds_dist)
            creds_dist = creds_dist[idx]
            distractors = candidate_entities_flatten[idx]
        else:
            # In case no other entity of the same type exists
            distractors = []
            creds_dist = np.array([], dtype=np.float32)

        distractors, idx = uniquifier(distractors, return_index=True)
        return dotdict(distractors=distractors[:n], creds=creds_dist[idx][:n].tolist(), cred_true=float(cred_true))



def credibility_divergent(lm : LanguageModel, candidate_prompts : list[str], compute_on : list[str], 
                          token_limiter_bridge: TokenLimitersCombinatorBridge, batch_size=32) -> torch.Tensor:
    

    inputs_ids, start, _ = find_start(candidate_prompts, compute_on, lm.hf_tokenizer)
    eos_tok_id = lm.hf_tokenizer.eos_token_id

    max_len = max(len(x) for x in inputs_ids)
    inputs_ids = torch.stack([F.pad(torch.tensor(input_ids), (0, max_len - len(input_ids)), 'constant', eos_tok_id) for input_ids in inputs_ids])

    attention_mask = ~(inputs_ids == eos_tok_id)
    start = torch.tensor(start)
    device = lm.device
    inputs_ids, attention_mask, start = inputs_ids.to(device), attention_mask.to(device), start.to(device)

    creds = divergent_logprob(inputs_ids, attention_mask, lm.hf_model, token_limiter_bridge, batch_size=batch_size, start=start, end_symb=eos_tok_id)
    return creds

def find_start(candidate_prompts, compute_on, tokenizer):
    compute_on_tokens = []
    start = []
    inputs_ids = []
    for cand_prompt, co in zip(candidate_prompts, compute_on):
        spans, input_ids = get_span_tokens(cand_prompt, co, tokenizer, return_input_ids_text=True)
        if len(spans) > 1:
            warnings.warn("""More than one object "%s" found in the sentence "%s". By default, the last match in the sentence is selected"""
                            % (co, cand_prompt))
        s = spans[-1][0]
        start.append(s)
        inputs_ids.append(input_ids)
        compute_on_tokens.append(input_ids[s:])
    return inputs_ids, start, compute_on_tokens
