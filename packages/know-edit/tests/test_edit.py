#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from know_edit.core import Action, Edit
from wikidata_tools.core import Entity, Relation, Triple


def test_edit_merge():
    tr1 = Triple(Entity("Q"), Relation("A"), Entity("B"))
    tr2 = Triple(Entity("Q"), Relation("A"), Entity("C"))
    tr3 = Triple(Entity("Q"), Relation("A"), Entity("D"))
    ac1 = Action.NEW
    ac2 = Action.NEW
    ac3 = Action.OBSOLETE
    tr2ac = {
        tr1: ac1,
        tr2: ac2,
        tr3: ac3,
    }
    
    edit1 = Edit((tr1, tr2), (ac1, ac2))
    edit2 = Edit((tr3,), (ac3,))

    edit_merge = Edit.merge([edit1, edit2])
    for tr, ac in edit_merge:
        assert tr in tr2ac and tr2ac[tr] == ac