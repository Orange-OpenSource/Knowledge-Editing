#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

"""Global configuration variables for ke-utils package.

This module defines global constants used throughout the project.
"""

import os

STORAGE_FOLDER = os.environ.get("STORAGE_FOLDER", "/wfd_build_storage")
