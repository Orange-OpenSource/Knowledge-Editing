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


STUDIED_ALGOS = [
    'FT',
    # 'MEND',
    'ROME',
    'MEMIT',
    'PROMPT',
    'GROME',
    'GRACE',
    # 'SERAC',
    # 'MELO',
    # 'PMET',
    'AlphaEdit',
    'IDENTITY',
    'LoRA'
]

STUDIED_MODELS = {
    "GPT2-XL" : ['gpt2-xl'],
    "GPT-J" : ['gpt-j-6b', 'gpt-j-6B'],
    "LLAMA2-7B" : ["llama-7b"]
}

MODEL2HFNAME = {
    "GPT2-XL" : 'gpt2-xl',
    "GPT-J" : 'EleutherAI/gpt-j-6b',
    "LLAMA2-7B" : "meta-llama/Llama-2-7b"
}

MAX_NUMBER_NEIGHBORS = 5
MAX_NUM_VERBS = 3

GPU_REQUIREMENTS_EDIT = defaultdict(dict)

for algo in STUDIED_ALGOS:
    GPU_REQUIREMENTS_EDIT[algo]['GPT2-XL'] = "gpu_mem_24"
    if algo != 'FT':
        GPU_REQUIREMENTS_EDIT[algo]['GPT-J'] = "gpu_mem_40"
        GPU_REQUIREMENTS_EDIT[algo]['LLAMA2-7B'] = "gpu_mem_40"
    else:
        GPU_REQUIREMENTS_EDIT[algo]['GPT-J'] = "gpu_mem_80"
        GPU_REQUIREMENTS_EDIT[algo]['LLAMA2-7B'] = "gpu_mem_80"
if 'MEND' in STUDIED_ALGOS:
    GPU_REQUIREMENTS_EDIT['MEND']['LLAMA2-7B'] = "gpu_mem_80"


GPU_REQUIREMENTS_KM = defaultdict(dict)

for algo in STUDIED_ALGOS:
    GPU_REQUIREMENTS_KM[algo]['GPT2-XL'] = "gpu_mem_24"
    GPU_REQUIREMENTS_KM[algo]['GPT-J'] = "gpu_mem_40"
    GPU_REQUIREMENTS_KM[algo]['LLAMA2-7B'] = "gpu_mem_40"
GPU_REQUIREMENTS_KM['PROMPT']['LLAMA2-7B'] = "gpu_mem_40"
GPU_REQUIREMENTS_KM['PROMPT']['GPT2-XL'] = "gpu_mem_40"
GPU_REQUIREMENTS_KM['PROMPT']['GPT-J'] = "gpu_mem_40"

EDIT_BATCH_SIZE = 20