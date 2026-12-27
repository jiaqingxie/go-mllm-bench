"""Reporting-only v0.2 scorer adapter; frozen inference/scorer files stay intact.

The only change rejects oversized integer values instead of raising OverflowError.
Ordinary finite inputs have identical scores. Apply only in this reporting process.
"""
import math
from unittest.mock import patch
from go_mllm_bench import metrics, protocol_v02

VERSION='0.2-dev-report-r1-overflow-safe'


def finite_number(value):
    if not isinstance(value,(int,float)) or isinstance(value,bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError,ValueError):
        return False


def valid_schema(value,task):
    with patch.object(metrics,'_valid_number',finite_number):
        return protocol_v02.valid_schema(value,task)


def score(records,rows,task):
    with patch.object(metrics,'_valid_number',finite_number):
        return protocol_v02.score(records,rows,task)
