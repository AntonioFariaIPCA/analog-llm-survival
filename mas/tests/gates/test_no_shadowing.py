"""
No local variable in the harness's long functions may shadow a module-level
name: a local `score = ...` in run_one would shadow the imported score() and
fail every GSM8K cell on its first answer (UnboundLocalError), which no CPU
gate exercises.  This catches the class statically.
"""
import os
import symtable

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src", "mas", "harness"))


def _shadowing(path):
    top = symtable.symtable(open(path).read(), path, "exec")
    module_names = {s.get_name() for s in top.get_symbols()
                    if s.is_imported() or s.is_assigned()}
    bad = []
    for fn in top.get_children():
        if fn.get_type() != "function":
            continue
        for s in fn.get_symbols():
            if s.is_local() and not s.is_parameter() \
                    and s.get_name() in module_names:
                bad.append(f"{fn.get_name()}: {s.get_name()}")
    return bad


def test_generate_has_no_shadowing_locals():
    assert _shadowing(os.path.join(SRC, "generate.py")) == []


def test_scoring_has_no_shadowing_locals():
    assert _shadowing(os.path.join(SRC, "scoring.py")) == []
