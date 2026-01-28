#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

import os
import os.path as osp

from ke_utils.globals import STORAGE_FOLDER


def remove_from_progress_file(name: str, command: str) -> None:
    """Remove a command from a progress tracking file.

    Used for tracking completed operations in the old codebase. Removes a specific
    command from the success file associated with the given name.

    Args:
        name (str): Name identifying the progress file
        command (str): Command string to remove from the file
    """
    # Code specific to old code base
    try:
        success_file = osp.join(
            STORAGE_FOLDER, "progress", name.replace(" ", "_") + ".success"
        )
        with open(success_file) as f:
            commands = [x.strip() for x in f]
            try:
                commands.remove(command)
                with open(success_file, "w") as f:
                    f.write("\n".join(commands))
            except ValueError:
                pass
    except FileNotFoundError:
        pass


def handle_mongodb_url(mongodb_url):
    """Resolve MongoDB URL from parameter, environment variable, or default.

    Returns the provided URL if not None, otherwise tries the MONGO_URL environment
    variable, and finally defaults to localhost.

    Args:
        mongodb_url: MongoDB connection URL or None

    Returns:
        str: Resolved MongoDB URL
    """
    if mongodb_url is None:
        mongodb_url = os.getenv("MONGO_URL")
        if mongodb_url is None:
            mongodb_url = "mongodb://127.0.0.1"
    return mongodb_url
