"""Feature engineering: pure functions over cleaned OHLCV frames.

Rule for every function here: the value at date t may use only rows <= t (no look-ahead).
tests/test_no_lookahead.py enforces this for every public feature builder.
"""
