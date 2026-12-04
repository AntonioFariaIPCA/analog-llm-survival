# Vendored: Google's IFEval checker (unmodified)

Source: https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
License: Apache-2.0 (LICENSE, from the same commit). Fetched .
Files are byte-identical to the source; only __init__.py (empty) was added.

```
60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf  instructions.py
ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc  instructions_registry.py
a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b  instructions_util.py
35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c  evaluation_lib.py
```

Used by mas/harness/scoring.py (task ifeval). Needs immutabledict, langdetect, nltk (punkt), absl.
