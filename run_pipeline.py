#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-shot entry point: generate, analyse, evaluate and report.

Equivalent to::

    python -m civicsignal all

Run it with no arguments to reproduce every artefact in ``outputs/``.
"""
from __future__ import annotations

import sys

from civicsignal.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:] or ["all"]
    raise SystemExit(main(argv))
