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
from abc import ABCMeta, abstractmethod
from collections import abc, defaultdict
import copy
from dataclasses import dataclass, field
import itertools
from math import prod
from typing import Any, Callable, Iterable

import numpy as np

import torch
from tqdm import tqdm
from ke_utils.glob_core import Mongoable
from wikidata_tools.core import Date, Entity, Group, Literal, Relation, Triple, TripleComp, TripleQuery, _gen_exact_match_query
from wikidata_tools.wikidata import TempWikidata, WikidataPrepStage
from lm_tools.core import CredibilityFunction, LanguageModel
from ke_utils.general import func2dict, logsumexp_by_group
from verb_tools.core import Template

class HyperTunable:
    def parameters(self) -> list[str]:
        """Return the path of each hyperparameter. Example of a path: "hyperparams.learning_rate"

        Returns:
            list[str]: List of hyperparameter paths
        """
        raise NotImplementedError

    def hyper_clone(self, new_hyperparams: dict[str, Any]) -> HyperTunable:
        """Returns a fresh copy of this object with new hyperparameters.

        Args:
            new_hyperparams (dict[str, Any]): Dictionary of hyperparameter paths and their new value

        Returns:
            HyperTunable: New instance with updated hyperparameters
        """
        raise NotImplementedError
    
    def gridsearch(self, hyperparams2values: dict[str, list], eval_fn : Callable[[HyperTunable], float]) -> dict:
        """Perform grid search over hyperparameters to find optimal values.

        Args:
            hyperparams2values (dict[str, list]): Dictionary mapping hyperparameter paths to lists of values to try
            eval_fn (Callable[[HyperTunable], float]): Evaluation function that takes a HyperTunable instance and returns a score

        Returns:
            list[dict]: List of dictionaries mapping hyperparameter configurations to their scores
        """
        lengths = [len(x) for x in hyperparams2values.values()]
        total_tests = prod(lengths)
        def iterate_hyperparams():
            all_configs = itertools.product(*[range(l) for l in lengths])
            for config in all_configs:
                hyperparams = {}
                for i, (param, values) in enumerate(hyperparams2values.items()):
                    hyperparams[param] = values[config[i]]
                yield hyperparams
        scores = []
        for hyperparams in tqdm(iterate_hyperparams(), "Hypertuning", total_tests):
            score = eval_fn(self.hyper_clone(hyperparams))
            scores.append({tuple(hyperparams.items()) : score})
        return scores

class KnowMeasure(Mongoable, metaclass=ABCMeta):
    def measure_temp(self, lm : LanguageModel, temp : Template) -> KnowMeasureReturn:
        raise NotImplementedError

    def measure_fact(self, lm : LanguageModel, fact : Triple, empty_templates : list[Template] | None = None, **kwargs) -> KnowMeasureReturn:
        if empty_templates is None:
            raise NotImplementedError
        if len(empty_templates) == 0:
            return None
        
        know_measures = [self.measure_temp(lm, temp.copy().inject(fact.subject, fact.object), **kwargs) for temp in empty_templates]
        results = [x.result for x in know_measures]
        does_knows = [x.does_know for x in know_measures]
        kwargs = dict(know_measure_info = self.infos(), lm_name=lm.lm_name, temp=[measure.temp for measure in know_measures], 
                                         result=np.array(results, dtype=np.float32).mean(0),
                                         does_know=np.array(does_knows, dtype=np.float32).mean(0),
                                         additional_data={
                                             'individual_results' : results,
                                             'individual_does_know' : does_knows
                                         })
        if isinstance(know_measures[0], DistKnowMeasureReturn):
            kwargs['neighbors'] = [measure.neighbors for measure in know_measures]
            kwargs['cred_true'] = [measure.cred_true for measure in know_measures]
            kwargs['cred_dist'] = [measure.cred_dist for measure in know_measures]
            kwargs['dist_temp'] = [measure.dist_temp for measure in know_measures]
            know_measure = DistKnowMeasureReturn(**kwargs)
        else:
            know_measure = KnowMeasureReturn(**kwargs)
        return know_measure
    
    @property
    def threshold(self) -> float:
        return 0



@dataclass
class KnowMeasureReturn(Mongoable):
    know_measure_info : dict
    lm_name : str
    temp : Template 
    result : tuple[float]
    does_know : bool = None
    tag : str = None
    additional_data : dict = field(default_factory=dict)

@dataclass
class DistKnowMeasure(KnowMeasure):   
    agg : DistKnowAggMetric
    obj_dist_finder : ObjectDistractorFinder
    cred_func : CredibilityFunction
    compute_cred_on_object : bool = True
    use_aliases : bool = True
    use_aliases_subject : bool = False
    other_correct_objects_can_be_distractors : bool = False
    end_sentence_with : str = ''
    consider_eos_token_for_logprob_compute : bool = True

    def measure_from_credibility(self, cred_true : float, cred_dist : tuple[float]) -> float:
        res = self.agg.compute(cred_true, cred_dist)
        return res

    def measure_from_know_return(self, know_return : KnowMeasureReturn):
        know_return : DistKnowMeasureReturn = copy.copy(know_return)
        know_return.result = self.agg.compute(know_return.cred_true, know_return.cred_dist)
        know_return.know_measure_info = self.infos()
        return know_return


    def infos(self) -> dict:
        return {
            'cls' : self.class_id(),
            'agg' : self.agg.infos(),
            'dist_finder' : self.obj_dist_finder.infos(),
            'cred_func' : self.cred_func.class_id(),
            'compute_cred_on' : str(self.compute_cred_on_object),
            'other_correct_objects_can_be_distractors' : self.other_correct_objects_can_be_distractors,
            "end_sentence_with" : self.end_sentence_with,
            "consider_eos_token_for_logprob_compute" : self.consider_eos_token_for_logprob_compute
        }

    def _compute_creds_agg(self, lm: LanguageModel, temp : Template, distractors : list[Entity]):
        objects_all_names = self.obj_dist_finder.kb.get_all_names_of_entity([temp.object] + distractors)
        subject_all_names = self.obj_dist_finder.kb.get_all_names_of_entity([temp.triple.subject])[0]
        if len(subject_all_names) == 0:
            subject_all_names = [temp.triple.subject.label]
        if not self.use_aliases_subject:
            subject_all_names = subject_all_names[:1]

        if not self.use_aliases:
            objects_all_names = [x[:1] for x in objects_all_names]
        objects_num_names = torch.tensor([len(x)*len(subject_all_names) for x in objects_all_names], dtype=torch.long)
        objects_all_names_flatten = list(itertools.chain(*objects_all_names))
        del objects_all_names
        all_templates = [temp.copy() for _ in range(len(objects_all_names_flatten)*len(subject_all_names))]
        distractors_and_true_with_repetition = np.repeat([temp.object] + distractors, objects_num_names)
        for t, dist, dist_label in zip(all_templates, distractors_and_true_with_repetition, objects_all_names_flatten):
            for subject_name in subject_all_names:
                t.delete(TripleComp.SUBJECT)
                t.delete(TripleComp.OBJECT)
                t.inject(sub=Entity(temp.subject.id, subject_name), obj=Entity(dist.id, dist_label))
            # correct_determiner_errors(t)
        with torch.no_grad():
            eos = lm.hf_tokenizer.eos_token if self.consider_eos_token_for_logprob_compute else ''
            compute_on = None if not self.compute_cred_on_object else [' ' + x + self.end_sentence_with + eos for x in objects_all_names_flatten]
            creds = lm.credibility_text([x.text + self.end_sentence_with + eos for x in all_templates], self.cred_func, batch_size=64, compute_on=compute_on) # Reduce batch_size if out-of-memory
            
        creds = creds.cpu()
        # Aggregate all names of entities
        creds_agg = logsumexp_by_group(creds, objects_num_names).float().numpy()

        return creds_agg, all_templates[objects_num_names[0]:]
    
    def computability_report(self, triples: list[Triple] | None = None, full_report=False) -> dict:
        """Generate a report of errors that will cause troubles when computing the knowledge measure

        Args:
            triples (list[Triple] | None, optional): Additional triples to check. Defaults to None.
            full_report (bool, optional): Check the whole knowledge base (can take a long time). Defaults to False.

        Returns:
            dict: {

                "missing_aliases_objects": objects in (subject, relation, object) triples that possess no aliases,

                "missing_rev_aliases_objects": (alias->object) couples that are missing in the knowledge base,
            
                "missing_subrels": (subject, relation) couples that are missing in the knowledge base,

                "missing_types_objects": Objects with no types.

            }

            "full__" and "triples__" prefixes indicate whether the key correspond to the full knowledge base or additional triples
            respectively. 
        """
        kb = self.obj_dist_finder.kb
        all_triples = [tr for tr in kb if not isinstance(tr.object, Literal)] if full_report else None
        report = {}

        # Aliases accessiblility
        def get_missing_aliases(entities : list[Entity]) -> tuple[list[Entity], list[tuple[Entity, Relation]]]:
            aliases = kb.get_all_names_of_entity(entities, show_progress=True)
            missing_aliases = [entities[i] for i, a in enumerate(aliases) if len(a) == 0]

            al2ent = defaultdict(list)
            for ent, als in zip(entities, aliases):
                for al in als:
                    al2ent[al].append(ent)
            al2ent_found = kb.find_from_label(list(al2ent), show_progress=True)
            missing_rev_aliases = []
            for al, entities_found in al2ent_found.items():
                entities_orig = set(al2ent[al])
                entities_found = set(entities_found)
                for miss_ent in entities_orig - entities_found:
                    missing_rev_aliases.append((al, miss_ent))
            return missing_aliases, missing_rev_aliases
        if full_report:
            report['full__missing_aliases_objects'], report['full__missing_rev_aliases_objects'] = get_missing_aliases([tr.object for tr in all_triples])
        if triples is not None:
            report['triples__missing_aliases_objects'], report['triples__missing_rev_aliases_objects'] = get_missing_aliases([tr.object for tr in triples])

        # Access to all (s,r,*)
        def get_missing_subrels(triples: list[Triple]) -> list[tuple[Entity, Relation]]:
            triples_other = list(kb.find(TripleQuery(subject=[tr.subject for tr in triples], relation=[tr.relation for tr in triples])))
            groups = Group.from_triples(triples_other)
            subrels_find = set((group.subject, group.relation) for group in groups)
            subrels_orig = set((tr.subject, tr.relation) for tr in triples)
            missing_subrel = subrels_orig - subrels_find
            return list(missing_subrel)
        if full_report:
            report['full__missing_subrels'] = get_missing_subrels(all_triples)
        if triples is not None:
            report['triples__missing_subrels'] = get_missing_subrels(triples)

        # Types accessibility
        def get_missing_types(entities: list[Entity]) -> list[Entity]:
            types = [self.obj_dist_finder.get_types(entity) for entity in entities]
            return [entities[i] for i, a in enumerate(types) if len(a) == 0]
        if full_report:
            report['full__missing_types_objects'] = get_missing_types([tr.object for tr in all_triples])
        if triples is not None:
            report['triples__missing_types_objects'] = get_missing_types([tr.object for tr in triples])

        if hasattr(self.obj_dist_finder, 'type2token_limiter'):
            type2token_limiter = self.obj_dist_finder.type2token_limiter
            def get_missing_types_in_type2token_limiter(entities: list[Entity]) -> list[Entity]:
                types = [self.obj_dist_finder.get_types(entity) for entity in entities]
                missing = [entities[i] for i,ts in enumerate(types) if all(t not in type2token_limiter for t in ts)]
                return missing
            if full_report:
                report['full__missing_types_tokenlimiter_objects'] = get_missing_types_in_type2token_limiter([tr.object for tr in all_triples])
            if triples is not None:
                report['triples__missing_types_tokenlimiter_objects'] = get_missing_types_in_type2token_limiter([tr.object for tr in triples])

        
        return report        

    def measure_temp(self, lm: LanguageModel, temp: Template, **kwargs) -> DistKnowMeasureReturn:
        assert temp.full, "The input template needs to be full (no blanks). Template found : %s" % temp
        distractors_info = self.obj_dist_finder.find_from_template(temp, self.agg.max_n, 
                                                                   keep_other_correct_objects=self.other_correct_objects_can_be_distractors,
                                                                   consider_eos_token_for_logprob_compute=self.consider_eos_token_for_logprob_compute, 
                                                                   **kwargs)
        distractors = distractors_info.distractors
        cred_dist = distractors_info.get('creds')
        cred_true = distractors_info.get('cred_true')
        if cred_dist is None and cred_true is None:
            creds_agg, all_templates = self._compute_creds_agg(lm, temp, distractors)
            cred_true, cred_dist = float(creds_agg[0]), creds_agg[1:].tolist()
        elif cred_true is None:
            # If Credibility of distractors was already computed
            creds_agg, all_templates = self._compute_creds_agg(lm, temp, [])
            cred_true = float(creds_agg[0])
        else:
            all_templates = None
            assert cred_dist is not None and cred_true is not None, "cred_dist and cred_true should be both computed by now"
            
        

        res = self.agg.compute(cred_true, cred_dist)
        return DistKnowMeasureReturn(self.infos(), lm.lm_name, temp, distractors, res, cred_true, cred_dist, all_templates)


class CredKnowMeasure(KnowMeasure):
    def __init__(self, cred_func : CredibilityFunction, compute_on : TripleComp = None, end_sentence_with = '') -> None:
        """A class to measure the knowledge of language models using simply the probability of a verbalization of a fact

        Args:
            cred_func (CredibilityFunction): Credibility function (e.g., log-probability function)
            compute_on (TripleComp, optional): To specify which part of the verbalization to compute probability on (choices : SUBJECT or OBJECT).
            Defaults to None, meaning compute the probability of the whole sentences.
            end_sentence_with (str, optional): for example, if compute_on=TripleComp.OBJECT, the computed probability is P(o + end_sentence_with | sentence). Defaults to ''. 
            NOTE: If end_sentence_with=None, end_sentence_with is equal to the EOS token of the tested language model.
        """
        super().__init__()
        self.cred_func = cred_func
        self.compute_on = compute_on
        self.end_sentence_with = end_sentence_with

    def infos(self) -> dict:
        return {
            'cls' : self.class_id(),
            'cred_func' : self.cred_func.class_id(),
            'compute_on' : self.compute_on,
            'end_sentence_with' : self.end_sentence_with
        }
    
    def measure_temp(self, lm: LanguageModel, temp: Template) -> float:
        co = None
        eos = self.end_sentence_with if self.end_sentence_with is not None else lm.hf_tokenizer.eos_token
        if self.compute_on is not None:
            assert temp.ends_with == self.compute_on
            temp = temp.copy()
            co = [' ' + temp.triple.get_comp(self.compute_on).label + eos]
        with torch.no_grad():
            res = lm.credibility_text([temp.text + eos], cred_func=self.cred_func, compute_on=co)[0].item()
        return KnowMeasureReturn(self.infos(), lm.lm_name, temp, res)
    
@dataclass
class DistKnowMeasureReturn(Mongoable):
    know_measure_info : dict
    lm_name : str
    temp : Template | list[Template]
    neighbors : list[Entity] | list[list[Entity]]
    result : tuple[float] | tuple[tuple[float]]
    cred_true : tuple[float] | tuple[tuple[float]]
    cred_dist : tuple[float] | tuple[tuple[float]]
    dist_temp: list[Template] | list[list[Template]]
    does_know: bool = None
    tag : str = None
    additional_data : dict = field(default_factory=dict)


    def plot(self):
        import plotext as plt
        plt.clear_figure()
        plt.scatter(self.know_measure.metric.n, self.result)
        plt.xlabel('n') 
        plt.ylabel("%s@n" % self.know_measure.metric.__class__.__name__)
        plt.ylim(0,1)
        # plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        plt.plot_size(80, 30)
        plt.show()

    @staticmethod
    def _to_str_one(ret : DistKnowMeasureReturn):
        verb_text = ret.temp.text
        verb_text = verb_text.replace(ret.temp.object.label, "\033[4m" + ret.temp.object.label + "\033[0m")
        verb_text = verb_text.replace(ret.temp.subject.label, "\033[4m" + ret.temp.subject.label + "\033[0m")
        res = """Object: %s
Verbalization: %s
LM: %s
Knowledge base: %s
Neighbors: %s
        """ % (ret.temp.object, verb_text, ret.lm_name, ret.know_measure_info, ret.neighbors)
        return res

    @property
    def is_compound(self) -> bool:
        return isinstance(self.temp, list)

    def split(self) -> list[DistKnowMeasureReturn]:
        if not self.is_compound:
            raise ValueError('This is not a compound DistKnowMeasureReturn')

        return [
            DistKnowMeasureReturn(
                self.know_measure_info, self.lm_name, self.temp[i], self.neighbors[i], self.additional_data.get('individual_results')[i],
                self.cred_true[i], self.cred_dist[i], self.dist_temp[i], self.does_know, self.tag
            )
            for i in range(len(self.temp))
        ]
    
    def __repr__(self) -> str:
        if not self.is_compound:
            return DistKnowMeasureReturn._to_str_one(self)
        splits = self.split()
        return '\n\n'.join(map(DistKnowMeasureReturn._to_str_one, splits))
    


class ObjectDistractorFinder(Mongoable, metaclass=ABCMeta):
    def __init__(self, kb : TempWikidata, use_kb_for_type_retrieval=False, additional_entity2types: list | None = None) -> None:
        self.kb = kb
        self.use_kb_for_type_retrieval = use_kb_for_type_retrieval
        self.additional_entity2types = [] if additional_entity2types is None else list(additional_entity2types)
        if self.use_kb_for_type_retrieval:
            kb_raw = kb.change_stage(WikidataPrepStage.ALMOST_RAW)
            self.additional_entity2types.append(func2dict(lambda *args, **kwargs: kb_raw.get_all_types_of_entity(*args, **kwargs)[0]))
        self.entity2types = {}

    def get_types(self, entity: Entity) -> list[Entity]:
        for entity2types in [self.entity2types] + self.additional_entity2types:
            types = entity2types.get(entity, [])
            if types != []:
                break
        return types

    def _to_json(self) -> dict | list:
        return dict(kb=self.kb)

    def infos(self) -> dict:
        return dict(cls=self.class_id(), kb_cls=self.kb.class_id(), kb_time=self.kb.time)

    @abstractmethod
    def find(self, triple : Triple, t : Date, n : int, keep_other_correct_objects=False, **kwargs) -> Iterable[Entity]:
        pass

    def find_from_template(self, template : Template, n : int, keep_other_correct_objects=False, **kwargs) -> Iterable[Entity]:
        return self.find(template.triple, template.time, n, keep_other_correct_objects, **kwargs)

    def load(self) -> None:
        pass

class DistKnowAggMetric(Mongoable, metaclass=ABCMeta):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__()
        if not isinstance(n, abc.Iterable):
            n = (n,)
        self.n = tuple(sorted(n))
        self.max_n = int(max(n))

    def _to_json(self) -> dict | list:
        return dict(n=self.n)

    def infos(self) -> dict:
        return dict(cls=self.class_id(), n=self.n)

    @abstractmethod
    def compute(self, know_correct : float, know_dist : list[float]) -> tuple[float]:
        pass


class StrictMetric(DistKnowAggMetric):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__(n)
        self._n_cp = list(self.n)[::-1]

    def compute(self, know_correct: float, know_dist: list[float]) -> tuple[float]:
        n_cp = list(self._n_cp)
        if len(n_cp) == 0:
            return tuple()
        to_check = n_cp.pop()-1
        success = True
        l = []
        for i, k in enumerate(know_dist):
            if to_check is None:
                if len(n_cp):
                    to_check = n_cp.pop()-1
                else:
                    break
            if success and k >= know_correct:
                success = False
            if i == to_check:
                l.append(float(success))
                to_check = None
            
        l += [None]*(len(n_cp)+int(to_check is not None))
        return l

        
class MeanMetric(DistKnowAggMetric):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__(n)
        self._n_min_1 = np.array(self.n) - 1
        self._max = self._n_min_1.max()
    
    def compute(self, know_correct: float, know_dist: list[float]) -> float | tuple[float] | None:
        l = np.array(know_dist)[:self._max+1]
        success = know_correct > l
        res = (success.cumsum() / np.arange(1, success.shape[0]+1))[self._n_min_1[self._n_min_1 < success.shape[0]]]
        res = res.tolist()
        res += [None]*(len(self.n) - len(res))
        return res
    

class LogMeanMetric(DistKnowAggMetric):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__(n)
        self._n_min_1 = np.array(self.n) - 1
        self._max = self._n_min_1.max()
    
    def compute(self, know_correct: float, know_dist: list[float]) -> float | tuple[float] | None:
        l = np.array(know_dist)[:self._max+1]
        errors = know_correct <= np.array(l)
        res = (1 - (np.log(errors.cumsum() + 1) / np.log(np.arange(1, errors.shape[0]+1)+1)))[self._n_min_1[self._n_min_1 < errors.shape[0]]]
        res = res.tolist()
        res += [None]*(len(self.n) - len(res))
        return res
    

class PosMetric(DistKnowAggMetric):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__(n)
        self._n_min_1 = np.array(self.n) - 1
        self._max = self._n_min_1.max()
    
    def compute(self, know_correct: float, know_dist: list[float]) -> float | tuple[float] | None:
        l = np.array(know_dist)[:self._max+1]
        success = (know_correct > np.array(l)).astype(np.float32)
        res = success[self._n_min_1[self._n_min_1 < success.shape[0]]]
        res = res.tolist()
        res += [None]*(len(self.n) - len(res))
        return res
    
class WeightMetric(DistKnowAggMetric):
    def __init__(self, n : int | tuple[int]) -> None:
        super().__init__(n)
        self._n_min_1 = np.array(self.n) - 1
        self._max = self._n_min_1.max()
    
    def compute(self, know_correct: float, know_dist: list[float]) -> float | tuple[float] | None:
        l = np.concatenate([[know_correct], know_dist[:self._max+1]])
        res = know_correct - np.logaddexp.accumulate(l)[1:]
        res = res[self._n_min_1[self._n_min_1 < res.shape[0]]]
        res = res.tolist()
        res += [None]*(len(self.n) - len(res))
        return res
    

