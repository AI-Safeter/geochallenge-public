"""Benchmark harness: build frozen query sets, run the agent on them, score the runs.

``python -m geochallenge.bench build|check|run|score``. Query sets keep only opaque
``sNN.jpg`` pixels and an id list; answers live in an examiner-only ``truth.json`` that
only the scorer reads, after the agent has exited. See ``sets.py`` for the layout.
"""
