#  Software Name : knowledge-editing
#  SPDX-FileCopyrightText: Copyright (c) 2025 Orange SA
#  SPDX-License-Identifier: MIT
# 
#  This software is distributed under the MIT License,
#  see the "LICENSE.txt" file for more details or https://spdx.org/licenses/MIT.html
# 
#  Authors: see CONTRIBUTORS.md
#  Software description: Expanding and improving factual knowledge updating evaluation 

from numpy import log
from know_measure.core import LogMeanMetric, MeanMetric, PosMetric, StrictMetric


def test_strict():
    m = StrictMetric(5)
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1]
    assert m.compute(10, [0,0,0,0,20,20,20]) == [0]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [0]
    assert m.compute(10, [0,0]) == [None]
    assert m.compute(10, [20,0]) == [None]

    m = StrictMetric(1)
    assert m.compute(10, [0]) == [1]

    m = StrictMetric([1])
    assert m.compute(10, [0]) == [1]

    m = StrictMetric([5,7])
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1,1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1,0]
    assert m.compute(10, [0,0,0,0,20,20,0]) == [0,0]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [0,0]
    assert m.compute(10, [0,0]) == [None, None]
    assert m.compute(10, [20,0]) == [None, None]

def test_mean():
    m = MeanMetric(5)
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1]
    assert m.compute(10, [0,0,0,0,20,20,20]) == [4/5]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [4/5]
    assert m.compute(10, [20,0,0,0,10,20,20]) == [3/5]
    assert m.compute(10, [0,0]) == [None]
    assert m.compute(10, [20,0]) == [None]

    m = MeanMetric(1)
    assert m.compute(10, [0]) == [1]

    m = MeanMetric([5,7])
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1,1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1,5/7]
    assert m.compute(10, [0,0,0,0,20,20,0]) == [4/5,5/7]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [4/5,4/7]
    assert m.compute(10, [0,0]) == [None, None]
    assert m.compute(10, [20,0]) == [None,None]

def test_pos():
    m = PosMetric(5)
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1]
    assert m.compute(10, [0,0,0,0,20,20,20]) == [0]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [0]
    assert m.compute(10, [20,0,0,0,10,20,20]) == [0]
    assert m.compute(10, [0,0]) == [None]
    assert m.compute(10, [20,0]) == [None]

    m = PosMetric(1)
    assert m.compute(10, [0]) == [1]

def test_log():
    m = LogMeanMetric(5)
    assert m.compute(10, [0,0,0,0,0,0,0]) == [1]
    assert m.compute(10, [0,0,0,0,0,20,20]) == [1]
    assert m.compute(10, [0,0,0,0,20,20,20]) == [1-log(1+1)/log(5+1)]
    assert m.compute(10, [0,0,0,0,10,20,20]) == [1-log(1+1)/log(5+1)]
    assert m.compute(10, [20,0,0,0,10,20,20]) == [1-log(2+1)/log(5+1)]
    assert m.compute(10, [0,0]) == [None]
    assert m.compute(10, [20,0]) == [None]

    m = LogMeanMetric(1)
    assert m.compute(10, [0]) == [1]