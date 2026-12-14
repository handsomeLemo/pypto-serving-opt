"""Probe logging — one switch for all A3_* wall-probe output.

Level scale (env A3_PROBE_LEVEL, re-read on every probe call):

  info     1 — routine lines only (uvicorn access log etc.); probes off
  debug    2 — adds every A3_* probe line (TTFT / PACKED / SCHED / HTTP / ...)

A3_WALL_PROBE is retired; it maps onto this scale.
"""
import os
import sys

_LEVELS = {"info": 1, "debug": 2}


def current_level():
    raw = os.environ.get("A3_PROBE_LEVEL", "info").strip().lower()
    return _LEVELS.get(raw, 1)


def probe(level, msg):
    """Emit *msg* to stdout when *level* <= current verbosity."""
    if current_level() >= level:
        print(msg, flush=True)


def debug(msg):
    probe(2, msg)


def info(msg):
    probe(1, msg)
