"""
Generic UI engine for StatLab: renders Home (Level 1), Suite (Level 2),
Detail/data-entry (Level 3), and Results pages from the registry, so no
per-test page has to be hand-written.

Split into navigation.py (Home/Suite pages), inputs.py (parameter widgets
and the Level 3 data-entry dispatch), tables.py (the row-building table
widget and its read-back helpers), and results.py (the results page).
"""
from core.ui.navigation import render_home, render_suite
from core.ui.inputs import render_detail
from core.ui.results import render_results

__all__ = ["render_home", "render_suite", "render_detail", "render_results"]
