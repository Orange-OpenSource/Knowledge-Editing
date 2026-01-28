#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

python experiments/nonfunct-edit-eval/single_edit.py --algo FT --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104
python experiments/nonfunct-edit-eval/single_edit.py --algo ROME --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104
python experiments/nonfunct-edit-eval/single_edit.py --algo MEMIT --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104
python experiments/nonfunct-edit-eval/single_edit.py --algo GRACE --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104
python experiments/nonfunct-edit-eval/single_edit.py --algo AlphaEdit --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104
python experiments/nonfunct-edit-eval/single_edit.py --algo LoRA --model GPT-J --seed  1 --nedits 1000 --present_time 20230227 --past_time 20210104