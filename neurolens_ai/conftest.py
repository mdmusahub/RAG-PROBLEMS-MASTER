"""
FILE:      conftest.py
PURPOSE:   Ensures the project root is on sys.path when pytest is invoked
           from any directory, so `import mathematics.psi` etc. always
           resolves to this project's packages rather than failing or
           (worse) resolving to an unrelated package of the same name.
INPUT:     n/a.
OUTPUT:    n/a (pytest auto-loads this file before collecting tests).
WHO CALLS IT: pytest (auto-discovered).
WHAT IT CALLS: nothing.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
