"""
Mathematics package — the real, testable core of NeuroLens AI.

Every function here is pure (NumPy + stdlib only, no Streamlit/DB/LangChain
imports) so it can be unit-tested in isolation and so nothing displayed in
the UI is ever a fabricated number: every value shown on screen traces
back to one of these functions being called on real input data.
"""
