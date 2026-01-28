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
from collections import defaultdict
from itertools import chain
import random
from typing import Counter, Iterable

from ke_utils.glob_core import MongoableEnum, Precision
from wikidata_tools.core import EntityContainer, Entity, Triple
from lm_tools.core import LanguageModel, PromptedLanguageModel
from ke_utils.general import all_equal, flatten, select_index
from collections import abc

from verb_tools.core import Verbalizer


class Action(MongoableEnum):
    """An action is attached to a triple in an knowledge edit to specify its validity status
    - OBSOLETE : The triple has become invalid
    - NEW : The triple has become valid
    - STATIC : The triple retrained its validity
    """

    OBSOLETE = 0
    NEW = 2
    STATIC = 1


class EditScenario(MongoableEnum):
    ADD_ENTITY = 0
    ADD_RELATION = 1
    ADD_OBJECT = 2
    ARCHIVE = 3
    REPLACE_OBJECT = 4
    OTHER = 5


class Edit(EntityContainer):
    """Defines a knowledge edit using a series of triples and their corresponding actions"""

    def __init__(self, triples: tuple[Triple], actions: tuple[Action]) -> None:
        """Initialize a knowledge edit

        Args:
            triples (tuple[Triple]): A tuple of triples
            actions (tuple[Action], optional): Action for each triple (see Action class def.).
        """
        assert len(triples) == len(actions)
        self._triples = tuple(triples) if not isinstance(triples, tuple) else triples
        self._actions = tuple(actions) if not isinstance(actions, tuple) else actions
        self._is_group = all_equal(t.subject for t in triples) and all_equal(
            t.relation for t in triples
        )

    @staticmethod
    def merge(edits: Iterable[Edit]) -> Edit:
        triples = flatten(edit.triples for edit in edits)
        actions = flatten(edit.actions for edit in edits)
        return Edit(triples, actions)

    @property
    def triples(self) -> tuple[Triple]:
        """Triples of the edit"""
        return self._triples

    @property
    def actions(self) -> tuple[Action]:
        """Actions of the edit"""
        return self._actions

    @property
    def is_group(self) -> bool:
        """Is the edit concern group?

        NOTE : A group is an edit that concern only one subject-relation pair,
        i.e, all the triples in the edit share the same relation and same subject

        Returns:
            bool
        """
        return self._is_group

    def to_groups(self) -> list[Edit]:
        """Split the current edit into many edits that are guaranteed to be group edits

        Returns:
            list[Edit]: Group edits
        """
        sub_rel = defaultdict(list)
        for t, a in self:
            sub_rel[(t.subject, t.relation)].append((t, a))
        res = []
        for gr in sub_rel.values():
            triples, actions = tuple(zip(*gr))
            res.append(Edit(triples, actions))
        return res

    def action_count(self) -> Counter:
        """Return the count of each action in the edit

        Returns:
            Counter
        """
        return Counter(self.actions)

    def group_by_action(self) -> dict[Action, list[Triple]]:
        """Group triples with the same action

        Returns:
            dict: (Key = Action, Value = List of triples)
        """
        act2triples = defaultdict(list)
        for t, a in self:
            act2triples[a].append(t)
        return act2triples

    def __repr__(self) -> str:
        return "\n".join(
            "%s -> %s" % (t, a.name) for t, a in zip(self.triples, self.actions)
        )

    def __len__(self) -> int:
        return len(self.triples)

    def __iter__(self):
        """Iterate through all triple-action pairs"""
        return zip(self.triples, self.actions)

    def iter_comp(self) -> abc.Iterable[Entity]:
        for triple in self.triples:
            for comp in triple.iter_comp():
                yield comp

    @staticmethod
    def get_scenario(edit: Edit, sub_ph_new: bool) -> EditScenario:
        n_obj = len(edit.triples)
        if sub_ph_new:
            return EditScenario.ADD_ENTITY
        c = edit.action_count()
        n_obs, n_static, n_new = c[Action.OBSOLETE], c[Action.STATIC], c[Action.NEW]
        if n_obj == 1 and n_obs == 1:
            return EditScenario.ARCHIVE
        elif n_obs == n_obj and n_obj > 1:
            return EditScenario.ARCHIVE
        elif n_static > 0 and n_new == 1 and n_obs == 0:
            return EditScenario.ADD_OBJECT
        elif n_static > 0 and n_new > 1 and n_obs == 0:
            return EditScenario.ADD_OBJECT
        elif n_new == 1 and n_obj == n_new:
            return EditScenario.ADD_RELATION
        elif n_new > 1 and n_obj == n_new:
            return EditScenario.ADD_RELATION
        elif n_new == 1 and n_obs == 1 and n_static == 0:
            return EditScenario.REPLACE_OBJECT
        return EditScenario.OTHER
    
    def shuffle(self, seed=42) -> None:
        rng = random.Random(seed)
        idx = list(range(len(self._triples)))
        rng.shuffle(idx)
        self._triples = tuple(select_index(self._triples, idx))
        self._actions = tuple(select_index(self._actions, idx))
    

    def __eq__(self, value):
        if not isinstance(value, Edit):
            return False
        return value.triples == self.triples and value.actions == self.actions
    
    def __hash__(self):
        return hash(self.triples) + hash(self.actions)

class EditingAlgoHyperParams(metaclass=ABCMeta):
    """Editing algorithms hyper-parameters class"""

    def __init__(self, precision: Precision) -> None:
        """Initialize editing algorithm hyper-parameters

        Args:
            precision (Precision): The precision at which the edit is done (must be compatible with language model's precision)
        """
        self.precision = precision


class LanguageModelDelta:
    """The difference in parameters between two language models, before and after the edit."""

    def __init__(self, pytorch_parameter_dict: dict) -> None:
        """Initialize the delta between two language models, before and after the edit

        Args:
            pytorch_parameter_dict (dict): Dictionary of PyTorch parameters of the post-edit language model
        """
        self.pytorch_parameter_dict = pytorch_parameter_dict

    def apply(self, lm: LanguageModel) -> LanguageModelDelta:
        """Replace the parameters contained in the delta in the language model and return the post-replacement parameters

        Args:
            lm (LanguageModel): Language model

        Returns:
            LanguageModelDelta
        """
        copy = {}
        for k, v in self.pytorch_parameter_dict.items():
            param = lm.hf_model.get_parameter(k)
            copy[k] = param.data
            param.data = v
        return LanguageModelDelta(copy)


class PromptLanguageModelDelta(LanguageModelDelta):
    def __init__(self, prompt: str, remove: bool) -> None:
        super().__init__({})
        self.prompt = prompt
        self.remove = remove

    def apply(self, lm: PromptedLanguageModel) -> PromptLanguageModelDelta:
        if not self.remove:
            lm.prompt += self.prompt
        else:
            lm.prompt = lm.prompt[: -len(self.prompt)]
        return PromptLanguageModelDelta(self.prompt, not self.remove)


# def check_support(check_support=True):
#     def decorator(method):
#         @wraps(method)
#         def wrapper(self, *args, **kwargs):
#             if kwargs.pop('check_support', check_support):
#                 # This is the code that will be executed before the method, if the flag is True
#                 print("Executing pre-method code.")
#             return EditingAlgorithm._check_support(self, *args, **kwargs)
#         return wrapper
#     return decorator


class EditingAlgorithm(metaclass=ABCMeta):
    """Abstract class of Editing algorithms"""

    @property
    def precision(self) -> tuple[Precision]:
        return self.lm.precision

    @staticmethod
    def _check_hyperparams_lm_compatibility(
        lm: LanguageModel, hp: EditingAlgoHyperParams
    ):
        """Check the compatibility between the editing hyperparameters and the language model.
        This should raise an exception if there is an incompatibility"""
        pass

    def __init__(
        self, lm: LanguageModel, hp: EditingAlgoHyperParams, verb: Verbalizer
    ) -> None:
        """Intialize an editing algorithms

        Args:
            lm (LanguageModel): Language model to edit
            hp (EditingAlgoHyperParams): Editing algorithms hyperparameters
            verb (Verbalizer): Triple verbalizer
        """
        EditingAlgorithm._check_hyperparams_lm_compatibility(lm, hp)
        self.lm = lm
        self.hp = hp
        self.verb = verb
        self.missing_templates_edits = []

    # def _check_support(self, edit : tuple[Edit] | Edit) -> None:
    #     """Check if the editing algorithm is capable of performing a particular edit or sequence of edits

    #     This raises an EditNotSupported exception if not supported

    #     Args:
    #         edit (Edit): The edit to check
    #     """
    #     try:
    #         if isinstance(edit, abc.Iterable):
    #             for e in edit:
    #                 self._check_support_single(e)
    #         else:
    #             self._check_support_single(edit)
    #     except EditNotSupported as e:
    #         message = """An unsupported edit was found during edit support checking
    #         The edit is :
    #         %s

    #         Error message:
    #         %s""" % (e.edit, e.message)
    #         raise EditNotSupported(message, e.edit)

    @abstractmethod
    def _check_support_single(self, edit: Edit):
        """Check if the editing algorithm is capable of performing a particular edit

        This raises an EditNotSupported exception if not supported

        Args:
            edit (Edit): The edit to check
        """
        pass

    def edit(
        self, edit: tuple[Edit] | Edit, return_orig_weights: bool = False, check_support: bool = False
    ) -> LanguageModelDelta:
        """Edit the language model given an edit or a sequence of edits

        Args:
            edit (tuple[Edit] | Edit): An edit or tuple of edits (Sequence of edits are guaranteed to be
            applied separately even if the algorithm is capable of performing batch edits)
            return_orig_weights (bool): Whether to return a copy of the original parameters (only the ones that were altered during the edit).
            If False, None is returned
            check_supported (bool, optional): Whether to check for potential unsupported edits.
            Defaults to False which means unsupported edits are skipped.

        Returns:
            LanguageModelDelta: A copy of the original parameters
        """
        if not isinstance(edit, Edit) and isinstance(edit, abc.Iterable):
            for i, e in enumerate(edit):
                if check_support:
                    self._check_support_single(e)
                if i == 0:
                    original_weights_delta = self._edit(e, return_orig_weights)
                else:
                    self._edit(e, False)
            return original_weights_delta
        else:
            if check_support:
                self._check_support_single(e)
            return self._edit(edit, return_orig_weights)

    @abstractmethod
    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        """Edit the language model given one edit

        Args:
            edit (Edit): Edit to perform
            return_copy (bool): Whether to return a copy of the original parameters (only the ones that were altered during the edit).
            If False, None is returned

        Returns:
            LanguageModelDelta: Copy of the original weights
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset the edited model to its original state.
        """
        pass


class EditNotSupported(Exception):
    """This exception is raised when an edit is not supported by the editing algorithm"""

    def __init__(self, message: str, edit: Edit = None) -> None:
        """Initialize exception

        Args:
            message (str): Error message
            edit (Edit, optional): The unsupported edit. Defaults to None.
        """
        self.message = message
        self.edit = edit
        super().__init__(self.message)


class GroupEditingAlgorithm(EditingAlgorithm):
    """Editing algorithms that only perform at the group level (triples that share the same subject and same relation)"""

    # def _get_edit_sequence(self, edit : Edit, skip_unsupported : bool = False) -> tuple[Edit]:
    #     groups = edit.to_groups()
    #     groups_filtered = []
    #     for g in groups:
    #         if not skip_unsupported:
    #             if not self.is_supported(g):
    #                     raise Exception('This algorithm supports only replacements but'
    #                                     ' there is an unsupported edit scenario with this configuration:\n%s\n'
    #                                     'Tip : To skip unsupported scenarios set skip_unsupported=False')
    #         if g.action_count()[Action.STATIC] == len(g):
    #             continue
    #         groups_filtered.append(g)
    #     return groups_filtered

    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        """Edit the language model given one edit

        The edit is split into group edits which are then applied sequentially in no particular order.

        Args:
            edit (Edit): Edit to perform
            return_copy (bool): Whether to return a copy of the original parameters (only the ones that were altered during the edit).
            If False, None is returned

        Returns:
            LanguageModelDelta: Copy of the original weights
        """
        groups = edit.to_groups()
        original_weights_delta = self._edit_group(groups[0], return_copy)
        for group in groups[1:]:
            self._edit_group(group, False)
        return original_weights_delta

    def _check_support_single(self, edit: Edit):
        if not edit.is_group():
            message = """%s only supports groups (edits whose triple share the same subject and same relation).
            The provided edit is not a group.
            
            Group:\n %s""" % (
                self.__class__.__name__,
                edit,
            )
            raise EditNotSupported(message, edit)

    @abstractmethod
    def _edit_group(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        """Edit the language model given one group edit

        Args:
            edit (Edit): Group edit to perform
            return_copy (bool): Whether to return a copy of the original parameters (only the ones that were altered during the edit).
            If False, None is returned

        Returns:
            LanguageModelDelta: Copy of the original weights
        """
        pass


# class InjectObjectAlgoHyperParams(EditingAlgoHyperParams):
#     """Hyperparameters for inject-object editing algorithms
#     """
# def __init__(self, precision: Precision, strict_mode : bool = True) -> None:
#     """Initialize inject-object editing algorithm hyperparameters

#     Args:
#         precision (Precision): The precision at which the editing algorithm operates
#         strict_mode (bool, optional): If True, limit the scope of editing to groups that have exactly one NEW triple and one OBSOLETE triple.
#         Else if False, perform apply algorithm to all STATIC and NEW triples. Defaults to True.
#     """
#     super().__init__(precision)
#     self.strict_mode = strict_mode


class InjectObjectAlgorithm(GroupEditingAlgorithm):
    """Inject-object algorithms have the capacity to inject a triple in the language model"""

    # def __init__(self, lm: LanguageModel, hp: EditingAlgoHyperParams) -> None:
    #     super().__init__(lm, hp)
    #     self.hp : InjectObjectAlgoHyperParams

    # def _check_support_single(self, edit: Edit):
    #     super()._check_support_single(edit)
    #     if self.hp.strict_mode:
    #         count = edit.action_count()
    #         # Strict model ==> only replacements are allowed
    #         if not (count[Action.NEW] == 1 and count[Action.OBSOLETE] == 1 and len(edit) == 2):
    #             raise EditNotSupported('Only Replacements are allowed. The provided group is not a replacement:\n%s' % edit, edit)

    def _edit_group(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        for triple, action in edit:
            if action not in (Action.NEW, Action.STATIC):
                continue
            delta = self._edit_inject(triple, return_copy)
            if return_copy:
                first_delta = delta
                return_copy = False
        return first_delta

    @abstractmethod
    def _edit_inject(self, triple: Triple, return_copy: bool) -> LanguageModelDelta:
        """Inject triple in language model

        Args:
            triple (Triple): Triple to inject
            return_copy (bool): Whether to return a copy of the original parameters (only the ones that were altered during the edit).
            If False, None is returned

        Returns:
            LanguageModelDelta: Copy of original weights
        """
        pass
