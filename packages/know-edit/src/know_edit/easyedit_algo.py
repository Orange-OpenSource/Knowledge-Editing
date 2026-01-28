#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from easyedit import BaseEditor, BatchEditor
from easyedit.editors import HPARAMS_ALG_DICT
from easyedit.globals import HPARAMS_FOLDER
from ke_utils.glob_core import Precision
from know_edit.evaluate.util import nethook
import torch
from verb_tools.options import BlankOut, Order
from .core import Action, Edit, LanguageModelDelta
from verb_tools.core import TemplateVerbalizer, VerbalizeConfig
from .algo import EditingAlgorithm
from lm_tools.core import LanguageModel
import os.path as osp



class EasyEditAlgorithm(EditingAlgorithm):
    def __init__(self, algorithm_name : str, hparams_filename : str, verb : TemplateVerbalizer, verb_config: VerbalizeConfig | None = None, 
                 action_to_inject = (Action.NEW,), edit_batch_size=None):
        hparams = HPARAMS_ALG_DICT[algorithm_name].from_hparams(osp.join(HPARAMS_FOLDER, algorithm_name, hparams_filename))
        self.easyedit_editor = BaseEditor.from_hparams(hparams)
        lm = LanguageModel(self.easyedit_editor.model, self.easyedit_editor.tok, precision=Precision.FLOAT32)
        super().__init__(lm, hparams, verb)
        self.algorithm_name = algorithm_name
        self.edits_in_batches = BatchEditor.is_batchable_method(algorithm_name)
        self.verb_config = verb_config
        if verb_config is None:
            self.verb_config = VerbalizeConfig(max_num_verbs=1, verb_tense=None, order=Order.STRAIGHT, blank_outs=(BlankOut.OBJECT,))
        self.action_to_inject = action_to_inject
        self.edit_batch_size = edit_batch_size
        # self._last_weights_copy = None
        self._failed = True

    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        prompts, target_new, subject = self.format_edit_in_easyedit_format(edit)
        if len(prompts) == 0:
            print(f"Edit\n{edit}\nThis edit is skipped because it is not supported by {self.algorithm_name}")
            self._failed = True
            return LanguageModelDelta({})
        batch_size_copy = getattr(self.easyedit_editor.hparams, 'batch_size', None)
        if self.edits_in_batches:
            edit_func = self.easyedit_editor.batch_edit
            self.easyedit_editor.hparams.batch_size = len(prompts) if self.edit_batch_size is None else self.edit_batch_size
        else:
            edit_func = self.easyedit_editor.edit
            self.easyedit_editor.hparams.batch_size = 1

        metrics, edited_model, weights_copy = edit_func(
            prompts=list(prompts),
            ground_truth=None,
            target_new=list(target_new),
            subject=list(subject),
            return_orig_weights=True,
            sequential_edit=True,
            keep_original_weight=False
        )
        # self._last_weights_copy = weights_copy
        self._easyedit_metrics_last_edit = metrics
        self.easyedit_editor.model = edited_model
        self.lm.hf_model = edited_model
        self.easyedit_editor.hparams.batch_size = batch_size_copy
        if self.algorithm_name == 'GRACE':
            # To avoid bug of "vocab_size do not exist" when applying the ApprOptDistractor knowledge measure
            self.lm.hf_model.config.vocab_size = self.lm.hf_model.model.config.vocab_size
        self._failed = False
        return LanguageModelDelta(weights_copy)
    
    def format_edit_in_easyedit_format(self, edit: Edit) -> tuple:
        data = []
        for tr, a in edit:
            if a not in self.action_to_inject:
                continue
            templates = self.verb.verbalize(tr, self.verb_config, skip_failed_verbalizations=True)
            if len(templates) == 0:
                self.missing_templates_edits.append((tr,a))
                continue
            prompt = templates[0].apply_str(tr.subject.label, '').rstrip()
            data.append((prompt, tr.object.label, tr.subject.label))
        if len(data):
            prompts, target_new, subject = list(zip(*data))
        else:
            prompts, target_new, subject = [], [], []
        return prompts, target_new, subject

    def _check_support_single(self, edit):
        raise NotImplementedError

    @staticmethod
    def config_is_possible(algorithm_name : str, hparams_filename : str):
        try:
            HPARAMS_ALG_DICT[algorithm_name].from_hparams(osp.join(HPARAMS_FOLDER, algorithm_name, hparams_filename))
            return True
        except FileNotFoundError:
            return False

    def reset(self) -> None:
        if self._failed:
            return
        orig_model = self.easyedit_editor.reset(self.easyedit_editor.model)
        if orig_model is not None:
            self.easyedit_editor.model = orig_model
            self.lm.hf_model = orig_model
