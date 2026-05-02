"""Marker file making ``tests/`` a real Python package.

Required so test modules can do ``from tests.vignette_utils import ...``
regardless of pytest's rootdir heuristics (which changed between pytest 7
and 9). Combined with ``pythonpath = ["."]`` in pyproject.toml, this keeps
qualified imports working on all supported pytest/Python versions.
"""
