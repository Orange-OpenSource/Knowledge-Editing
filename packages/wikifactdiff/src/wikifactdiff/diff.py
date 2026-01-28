#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from collections import Counter, abc
import os
from typing import Iterable

from tqdm import tqdm
from wikidata_tools.build_wd.wikifactdiff_builder import (
    DockLayoutExample,
    TaskLauncher,
    progress_folder,
)
from know_edit.core import Action, Edit
from ke_utils.glob_core import Blueprint
from ke_utils.globals import STORAGE_FOLDER
from wikidata_tools.core import Entity, Relation, TimedTriple, TripleQuery
from wikidata_tools.wikidata import (
    TempWikidata,
    WikidataPrepStage,
    _adapt_to_iter,
    _get_interval,
    remove_from_progress_file,
)
import os.path as osp
from pymongo.collection import Collection


def _build_mongo_query(query: TripleQuery) -> tuple[dict, dict]:
    query_mdb = {}
    subject, relation = query.subject, query.relation
    if subject is not None:
        query_mdb["_id.ent_id"] = _adapt_to_iter(subject)
    if relation is not None:
        query_mdb["_id.prop_id"] = _adapt_to_iter(relation)
    return query_mdb, {}


class WikiFactDiff(Blueprint):
    QUERY_BATCHSIZE = 1000
    DECISION2ACTION = {
        "forget": Action.OBSOLETE,
        "learn": Action.NEW,
        "keep": Action.STATIC,
    }

    def __init__(self, wd_old: TempWikidata, wd_new: TempWikidata) -> None:
        super().__init__()
        self.wd_new = wd_new
        self.wd_old = wd_old

        self.db = self.wd_new.db
        assert (
            self.wd_old.time_date < self.wd_new.time_date
        ), "The new Wikidata must be more recent than the old one!"
        assert (
            self.wd_old.stage == WikidataPrepStage.PREPROCESSED == self.wd_new.stage
        ), "All Wikidata used here must be of stage WikidataPrepStage.PREPROCESSED!"
        self._size = None
        self._wd_new_raw = TempWikidata(self.wd_new.time, WikidataPrepStage.ALMOST_RAW)

    @staticmethod
    def _clean_update(update: Edit):
        count_objects = Counter([y.object.label for y in update.triples])
        if len(count_objects) == len(update.triples):
            return update
        new_objects = []
        for k, v in count_objects.items():
            if v == 1:
                new_objects.extend([(y, a) for y, a in update if y.object.label == k])
                continue
            decisions = list([a for y, a in update if y.object.label == k])
            count_decisions = Counter(decisions)
            n_learn = count_decisions.get(Action.NEW, 0)
            n_forget = count_decisions.get(Action.OBSOLETE, 0)
            n_keep = count_decisions.get(Action.STATIC, 0)
            if n_learn == 0 and n_forget > 0 and n_keep == 0:
                new_objects.append(
                    [(y, a) for y, a in update if y.object.label == k][0]
                )
            elif n_learn > 0 and n_forget == 0 and n_keep >= 0:
                # We retain the first "keep" by default (since labels are ordered increasingly)
                new_objects.append(
                    [
                        (y, a)
                        for y, a in update
                        if y.object.label == k
                        and (a == Action.STATIC if n_keep > 0 else True)
                    ][0]
                )
            elif n_learn == 0 and n_forget == 0 and n_keep > 0:
                new_objects.append(
                    [(y, a) for y, a in update if y.object.label == k][0]
                )
            else:
                return None
        triples, actions = list(zip(*new_objects))
        if all(a == Action.STATIC for a in actions):
            return None
        return Edit(triples, actions)

    def _build(self) -> None:
        # assert self.wiki_pop_new.built(), "Wikidata popularity tool, on the new Wikidata, must be built before building WikiFactDiff"
        for wd in (self.wd_new, self.wd_old):
            if not wd.built():
                raise Exception(
                    "Wikidata at time %s must be built before building WikiFactDiff"
                    % wd.time
                )

        tasks = self._get_build_tasks()
        runner = TaskLauncher(tasks)

        os.makedirs(progress_folder, exist_ok=True)
        os.makedirs(osp.join(STORAGE_FOLDER, "errors"), exist_ok=True)
        runner.run()
        app = DockLayoutExample(runner, tasks)
        app.run()
        print("%s built successfully!!" % self)

    def built(self) -> bool:
        return self.collection_name in self.db.list_collection_names()

    def _destroy(self) -> None:
        for name, command, _ in self._get_build_tasks():
            remove_from_progress_file(name, command)
        self.collection.drop()
        self.db.get_collection(self._diff_collection_name).drop()

    @property
    def collection_name(self) -> str:
        return WikiFactDiff.generate_collection_name(self.wd_old, self.wd_new)

    @property
    def collection(self) -> Collection:
        return self.db.get_collection(self.collection_name)

    @staticmethod
    def generate_collection_name(wd_old: TempWikidata, wd_new: TempWikidata) -> str:
        return f"wikifactdiff__{wd_old.time + wd_old._suffix_name}__{wd_new.time + wd_new._suffix_name}"

    @property
    def _diff_collection_name(self) -> str:
        return f"wikidiff__{self.wd_old.time + self.wd_old._suffix_name}__{self.wd_new.time + self.wd_new._suffix_name}"

    @property
    def _physically_new_entities_collection_name(self) -> str:
        return "physically_new_entities__%s__%s" % (self.wd_old.time + self.wd_old._suffix_name, self.wd_new.time + self.wd_new._suffix_name)

    def _get_build_tasks(self):
        old_wd, new_wd, wfd_name = (
            self.wd_old.collection_name,
            self.wd_new.collection_name,
            self.collection_name,
        )
        time_old, time_new = self.wd_old.time, self.wd_new.time
        diff_name = self._diff_collection_name
        tasks = [
            (
                "Compute Wikidata difference",
                f"build_wd/wikidata_scripts/compute_diff.py --old_wd_coll_name {old_wd} --new_wd_coll_name {new_wd} --out_coll_name {diff_name} --time_old {time_old} --time_new {time_new}",
                [],
            ),
            (
                "Create WikiFactDiff (Triples)",
                f"build_wd/wikidata_scripts/create_wikifactdiff_triples.py --diff_coll_name {diff_name} --wfd_coll_name {wfd_name} --time_old {time_old} --time_new {time_new}",
                ["Compute Wikidata difference"],
            ),
        ]

        return tasks

    def iter_updates(
        self, print_errors=False, clean=False, show_progress=False
    ) -> Iterable[Edit]:
        updates = []
        cursor = self.collection.find()
        if show_progress:
            cursor = tqdm(
                cursor, desc="Iterating through WikiFactDiff", total=len(self)
            )
        for update in cursor:
            try:
                triples = []
                actions = []
                subject = Entity(update["_id"]["ent_id"])
                relation = Relation(update["_id"]["prop_id"])
                for obj in update["snaks"]:
                    obj_ent = TempWikidata._get_value(obj["value"])
                    interval = _get_interval(obj)
                    triples.append(TimedTriple(subject, relation, obj_ent, interval))
                    actions.append(WikiFactDiff.DECISION2ACTION[obj["decision"]])
                update = Edit(triples, actions)
                if clean:
                    updates.append(update)
                else:
                    yield update
            except ValueError as e:
                if print_errors:
                    print(e)
        if clean:
            self._wd_new_raw.inject_info(updates)
            if show_progress:
                updates = tqdm(updates, desc="Clean WikiFactDiff")
            updates = [WikiFactDiff._clean_update(u) for u in updates]
            updates = [u for u in updates if u is not None]
            yield from updates

    def has_changed(self, query: TripleQuery) -> bool:
        try:
            next(self.find(query))
            return True
        except StopIteration:
            return False

    def is_ph_new_batch(self, ents: list[Entity]) -> list[bool]:
        cursor = self.db.get_collection(
            self._physically_new_entities_collection_name
        ).find({"_id": {"$in": [x.id for x in ents]}})
        ent_found = set(Entity(x["_id"]) for x in cursor)
        res = [x in ent_found for x in ents]
        return res

    def is_ph_new(self, ents: Iterable[Entity]) -> Iterable[bool]:
        batch = []
        for i, ent in enumerate(ents, 1):
            batch.append(ent)
            if i % self.__class__.QUERY_BATCHSIZE == 0:
                yield from self.is_ph_new_batch(batch)
                batch.clear()
        else:
            yield from self.is_ph_new_batch(batch)

    def find(self, query: TripleQuery) -> Iterable[tuple[TimedTriple, Action]]:
        subject, relation, object = query.subject, query.relation, query.object
        if isinstance(subject, abc.Iterable):
            subs = []
            for i, ent in enumerate(subject, start=1):
                subs.append(ent)
                if i % self.__class__.QUERY_BATCHSIZE == 0:
                    for tr in self.find_batch(type(query)(subs, relation, object)):
                        yield tr
                    subs.clear()
            else:
                for tr in self.find_batch(type(query)(subs, relation, object)):
                    yield tr

        else:
            for tr in self.find_batch(query):
                yield tr

    def find_batch(self, query: TripleQuery) -> Iterable[tuple[TimedTriple, Action]]:
        subject, relation, object = query.subject, query.relation, query.object
        query_mdb, project = _build_mongo_query(query)

        object_not_none = object is not None
        if object_not_none:
            if isinstance(object, abc.Iterable):
                object = list(object)
            else:
                object = [object]

        cursor = self.collection.find(query_mdb, project)
        for upd in cursor:
            try:
                subject, relation = Entity(upd["_id"]["ent_id"]), Relation(
                    upd["_id"]["prop_id"]
                )
                triples, actions = [], []
                for obj in upd["snaks"]:
                    obj_ent = TempWikidata._get_value(obj["value"])
                    interval = _get_interval(obj)
                    triple = TimedTriple(subject, relation, obj_ent, interval)
                    action = WikiFactDiff.DECISION2ACTION[obj["decision"]]
                    triples.append(triple)
                    actions.append(action)
                yield from zip(triples, actions)
            except ValueError:
                pass

    def __len__(self) -> int:
        if self._size is not None:
            return self._size
        self._size = self.collection.estimated_document_count()
        return self._size

    def __iter__(self) -> Iterable[Edit]:
        return self.iter_updates()
