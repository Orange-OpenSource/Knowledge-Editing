#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from pathlib import Path
import re


def get_already_done_experiments():
    dir = Path(__file__).parent / Path('outputs')
    experiments_done = [ ]
    for x in dir.glob('*.pkl'):
        experiment = extract_metadata_from_filename(x.name)
        experiments_done.append(experiment)
    return experiments_done


def extract_metadata_from_filename(filename : str) -> str:
    m = re.findall(r"(.+?)=(.+?)(\_\_|.pkl)", filename)
    metadata = {x:y for x,y,_ in m}
    return metadata