# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select the A3 graph topology before binding its kernel shapes."""

import argparse

from .checkpoint_format import AttentionFormat

SUPPORTED_TP_SIZES = (1, 2, 4)
EP_SIZE = 16
_tp = 4
_attention = AttentionFormat()
_bound = False


def configure(tp, dp=None, ep=EP_SIZE, *, checkpoint=None):
    global _tp, _attention
    if tp not in SUPPORTED_TP_SIZES or ep != EP_SIZE or dp not in (None, EP_SIZE // tp):
        raise ValueError("A3 requires TP1/2/4 and DP * TP = EP = 16")
    if _bound and tp != _tp:
        raise ValueError("A3 graph topology is already bound in this process")
    if checkpoint is not None:
        requested = AttentionFormat.read(checkpoint)
        if _bound and requested != _attention:
            raise ValueError("Select the checkpoint before importing the A3 model kernels")
        _attention = requested
    _tp = tp


def attention_format():
    return _attention


def configure_cli(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--tp", type=int, default=_tp)
    parser.add_argument("--dp", type=int)
    parser.add_argument("--ep", type=int, default=EP_SIZE)
    parser.add_argument("--checkpoint")
    args, _ = parser.parse_known_args(argv)
    configure(args.tp, args.dp, args.ep, checkpoint=args.checkpoint)


def current():
    global _bound
    _bound = True
    return _tp, EP_SIZE // _tp, EP_SIZE
