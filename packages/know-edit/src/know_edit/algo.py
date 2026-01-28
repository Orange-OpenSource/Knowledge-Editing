#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from .evaluate.rome.rome_main import apply_rome_to_model, ROMEOptions as ROMEOptions
from .evaluate.rome_exp.rome_main import apply_rome_exp_to_model
from .evaluate.memit.memit_main import apply_memit_to_model, MEMITHyperParams as MEMITOptions
from .evaluate.baselines.ft.ft_main import apply_ft_to_model, FTHyperParams as FTOptions
from .evaluate.baselines.mend.mend_main import MendRewriteExecutor, MENDHyperParams as MENDOptions
from .core import Action, EditNotSupported, EditingAlgorithm, LanguageModelDelta, InjectObjectAlgorithm, Edit, EditingAlgoHyperParams, PromptLanguageModelDelta
from ke_utils.glob_core import Precision
from wikidata_tools.core import Date, Triple, TripleComp
from lm_tools.core import LanguageModel, PromptedLanguageModel
from verb_tools.core import TemplateVerbalizer, VerbalizeConfig, Verbalizer
from verb_tools.options import DateIndicator, Tense


apply_mend_to_model = MendRewriteExecutor().apply_to_model

def _prepare_edit_meng(verb : TemplateVerbalizer, triple : Triple) -> dict:
    """Prepares input for ROME given the triple to inject

    Args:
        triple (Triple): Triple to inject

    Returns:
        dict: Input to ROME
    """
    to_d = lambda x : {'id': x.object.id, 'str' : x.object.label}
    template = verb.verbalize(triple, VerbalizeConfig(ends_with=TripleComp.OBJECT))[0]
    prompt = template.apply_str('{}', '').rstrip()
    d = {'subject' : triple.subject.label, 'relation_id' : triple.relation.id, 
            'target_true' : None, 'target_new' : to_d(triple),
        #  "prompt" : new_edit.cloze.replace(' ____', '').replace("XXXX", '{}')
        "prompt" : prompt
        }
    return [d]

def _check_obsolete_only_not_exist(alg_name : str, edit : Edit) -> None:
    for g in edit.to_groups():
        if g.action_count()[Action.OBSOLETE] and len(g) == 1:
            message = """Group edits with only obsolete facts are not supported by %s.
            
            Problematic group:
            %s""" % (alg_name, g)
            raise EditNotSupported(message, g)

class ROMEHyperParams(EditingAlgoHyperParams):
    """ROME Hyper-parameters"""
    def __init__(self, options : ROMEOptions, precision: Precision) -> None:
        super().__init__(precision)
        self.options = options

class ROME(InjectObjectAlgorithm):
    """ROME Algorithm
    """
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, )
    
    

    def __init__(self, lm: LanguageModel, hp: ROMEHyperParams, verb : Verbalizer) -> None:
        super().__init__(lm, hp, verb)
        self.hp : ROMEHyperParams
        assert hp.precision in ROME.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)

    def _edit_inject(self, triple: Triple, return_copy: bool) -> LanguageModelDelta:
        _, original_weights = apply_rome_to_model(self.lm.hf_model, self.lm.hf_tokenizer, 
                                                  [_prepare_edit_meng(self.verb, triple)], self.hp.options, return_orig_weights=return_copy)
        if return_copy:
            return LanguageModelDelta(original_weights)
        else:
            return None

class GROME(EditingAlgorithm):
    """GROME Algorithm
    """
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, )
    
    def __init__(self, lm: LanguageModel, hp: ROMEHyperParams, verb : Verbalizer, optimize_bad_answers_tozero = False) -> None:
        super().__init__(lm, hp, verb)
        self.hp : ROMEHyperParams
        # assert hp.precision in GROME.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)
        self.optimize_bad_answers_tozero = optimize_bad_answers_tozero
        self._delta_to_orig = None
        
    def _check_support_single(self, edit: Edit):
        _check_obsolete_only_not_exist(self.__class__.__name__, edit)


    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta | None:
        for i, g in enumerate(edit.to_groups()):
            if len(g.group_by_action()[Action.NEW]) == 0:
                continue
            request, missing = self._prepare_edit_meng(self.verb, g)
            if request is None:
                self.missing_templates_edits.extend(missing)
                continue
            

            _, prev_weights = apply_rome_exp_to_model(self.lm.hf_model, self.lm.hf_tokenizer, 
                                                    request, self.hp, return_orig_weights=i == 0 and return_copy, device = self.lm.device)
            if i == 0:
                original_weights = prev_weights
        self._delta_to_orig = LanguageModelDelta(original_weights)
        if return_copy:
            return self._delta_to_orig
        else:
            return None

    @staticmethod
    def _prepare_edit_meng(verb : TemplateVerbalizer, edit : Edit) -> dict:
        """Prepares input for GROME given the Edit object to perform

        Args:
            verb: Verbalizer used to convert triples to natural language factual queries
            edit (Edit): Edit to perform

        Returns:
            dict: Input to GROME
        """
        assert edit.is_group
        action2triples = edit.group_by_action()
        # good_answers = [tr.object.label for tr in action2triples[Action.NEW] + action2triples[Action.STATIC]]
        # bad_answers = [tr.object.label for tr in action2triples[Action.OBSOLETE]]
        good_answers = [tr.object.label for tr in action2triples[Action.NEW]]
        bad_answers = []
        templates = [verb.verbalize(triple, VerbalizeConfig(ends_with=TripleComp.OBJECT), skip_failed_verbalizations=True) 
                     for triple in action2triples[Action.NEW]]
        empty = [(tr, Action.NEW) for tr, temp in zip(action2triples[Action.NEW], templates) if len(temp) == 0]
        if empty:
            return None, empty
        prompt = [template[0].apply_str('{}', '').rstrip() for template in templates]

        d = {'subject' : templates[0][0].triple.subject.label, 'good_answers' : good_answers,
             'bad_answers': bad_answers,
            "update_prompt" : prompt
            }
        return [d], None
    
    def reset(self) -> None:
        assert self._delta_to_orig is not None
        self._delta_to_orig.apply(self.lm)
        self._delta_to_orig = None

        
class MEMITHyperParams(EditingAlgoHyperParams):
    """MEMIT Hyper-parameters"""
    def __init__(self, options : MEMITOptions, precision: Precision) -> None:
        super().__init__(precision)
        self.options = options

class MEMIT(EditingAlgorithm):
    """MEMIT Algorithm 
    """
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, )
    
    

    def __init__(self, lm: LanguageModel, hp: MEMITHyperParams, verb : Verbalizer) -> None:
        super().__init__(lm, hp, verb)
        self.hp : MEMITHyperParams
        assert hp.precision in MEMIT.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)

    def _check_support_single(self, edit: Edit):
        _check_obsolete_only_not_exist(self.__class__.__name__, edit)

    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        edits = []
        for g in edit.to_groups():
            for triple, action in g:
                if action == Action.OBSOLETE:
                    continue
                edit = _prepare_edit_meng(self.verb, triple)
                edits.append(edit)
        
        _, original_weights = apply_memit_to_model(self.lm.hf_model, self.lm.hf_tokenizer, 
                                                  edits, self.hp.options, return_orig_weights=return_copy)
        if return_copy:
            return LanguageModelDelta(original_weights)
        else:
            return None
        

class FTHyperParams(EditingAlgoHyperParams):
    """Finetuning Hyper-parameters"""
    def __init__(self, options : FTOptions, precision: Precision) -> None:
        super().__init__(precision)
        self.options = options

class FT(EditingAlgorithm):
    """Finetuning Algorithm 
    """
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, )    

    def __init__(self, lm: LanguageModel, hp: FTHyperParams, verb : Verbalizer) -> None:
        super().__init__(lm, hp, verb)
        self.hp : FTHyperParams
        assert hp.precision in FT.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)

    def _check_support_single(self, edit: Edit):
        for g in edit.to_groups():
            if g.action_count()[Action.OBSOLETE] and len(g) == 1:
                message = """Group edits with only obsolete facts are not supported by %s.
                
                Problematic group:
                %s""" % (self.__class__.__name__, g)
                raise EditNotSupported(message, g)

    def _edit(self, edit: Edit, return_copy: bool) -> LanguageModelDelta:
        edits = []
        for g in edit.to_groups():
            for triple, action in g:
                if action == Action.OBSOLETE:
                    continue
                edit = _prepare_edit_meng(self.verb, triple)
                edits.append(edit)
        
        _, original_weights = apply_ft_to_model(self.lm.hf_model, self.lm.hf_tokenizer, 
                                                  edits, self.hp.options, return_orig_weights=return_copy)
        if return_copy:
            return LanguageModelDelta(original_weights)
        else:
            return None
        

    
class MENDHyperParams(EditingAlgoHyperParams):
    """MEND Hyper-parameters"""
    def __init__(self, options : MENDOptions, precision: Precision) -> None:
        super().__init__(precision)
        self.options = options

class MEND(InjectObjectAlgorithm):
    """MEND Algorithm
    """
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, )
    
    

    def __init__(self, lm: LanguageModel, hp: MENDHyperParams, verb : Verbalizer) -> None:
        super().__init__(lm, hp, verb)
        self.hp : MENDHyperParams
        assert hp.precision in MEND.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)

    def _edit_inject(self, triple: Triple, return_copy: bool) -> LanguageModelDelta:
        _, original_weights = apply_mend_to_model(self.lm.hf_model, self.lm.hf_tokenizer, 
                                                  _prepare_edit_meng(self.verb, triple), self.hp.options, return_orig_weights=return_copy)
        if return_copy:
            return LanguageModelDelta(original_weights)
        else:
            return None


class PROMPTHyperParams(EditingAlgoHyperParams):
    def __init__(self, precision: Precision, prompts_to_include=['present'], T_old : Date = None) -> None:
        super().__init__(precision)
        assert not 'past' in prompts_to_include or T_old is not None
        self.T_old = T_old
        self.prompts_to_include = prompts_to_include
        self.config_new = VerbalizeConfig(ends_with=TripleComp.OBJECT)
        if T_old:
            self.config_old = VerbalizeConfig(verb_tense=Tense.PAST, ends_with=TripleComp.OBJECT, temporal_indicator=DateIndicator(T_old))
        else:
            self.config_old = None

class PROMPT(EditingAlgorithm):
    SUPPORTED_PRECISIONS = (Precision.BFLOAT16, Precision.FLOAT16, Precision.FLOAT32)
    def _check_support_single(self, edit: Edit):
        pass

    def __init__(self, lm: PromptedLanguageModel, hp: PROMPTHyperParams, verb : Verbalizer) -> None:
        assert isinstance(lm, PromptedLanguageModel)
        super().__init__(lm, hp, verb)
        self.hp : PROMPTHyperParams
        assert hp.precision in PROMPT.SUPPORTED_PRECISIONS, "%s does not support %s precision" % (self.__class__.__name__, hp.precision.name)
        self._delta_to_orig = None

    def _edit(self, edit: Edit, return_copy: bool) -> PromptLanguageModelDelta:
        prompt = ''
        a = sorted(list(edit), key=lambda x : x[1].value)
        if self.hp.prompts_to_include[0] == 'present':
            a = a[::-1]
        for triple, action in a:
            prompt_to_add = ''
            present_temps = self.verb.verbalize(triple, config=self.hp.config_new, skip_failed_verbalizations=True)
            past_temps = self.verb.verbalize(triple, config=self.hp.config_old, skip_failed_verbalizations=True)
            try:
                if action == Action.NEW and 'present' in self.hp.prompts_to_include:
                    prompt_to_add += present_temps[0].text + '. '
                if action == Action.OBSOLETE and 'past' in self.hp.prompts_to_include:
                    prompt_to_add += past_temps[0].text + '. '
            except IndexError:
                self.missing_templates_edits.append((triple, action))
                continue
            prompt += prompt_to_add

        self._delta_to_orig = PromptLanguageModelDelta(prompt, False).apply(self.lm)
        if return_copy:
            return self._delta_to_orig
        else:
            return None
    
    def reset(self) -> None:
        assert self._delta_to_orig is not None
        self._delta_to_orig.apply(self.lm)
        self._delta_to_orig = None

class Identity(EditingAlgorithm):
    def _check_support_single(self, edit: Edit):
        pass
    
    def __init__(self, lm: LanguageModel) -> None:
        super().__init__(lm, None, None)

    def _edit(self, edit : Edit, return_copy: bool) -> LanguageModelDelta:
        return LanguageModelDelta({}) if return_copy else None
    
    def reset(self) -> None:
        pass
