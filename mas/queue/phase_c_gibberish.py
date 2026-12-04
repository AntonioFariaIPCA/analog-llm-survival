"""phase_c_gibberish.py -- gibberish detection/classification of saved answers, for viewing only.

Reads saved answers (artifacts/results/<run_id>.jsonl, or the 320-item human-rated
calibration set in paper/intelligibility/) and asks the local vLLM server
(DiffusionGemma, OpenAI-compatible, default http://127.0.0.1:8100/v1) to label each:

    READABLE | PARTLY | GIBBERISH   + a failure type + where it first goes bad

shown next to the study's own signals and, for the calibration set, the human label.
Nothing under artifacts/ or paper/ is written; the only file written is a
classification cache under ~/.cache/phasec_gibberish/.
"""
import hashlib, json, os, re, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); MAS = os.path.dirname(HERE)
RES = os.path.join(MAS, "artifacts", "results")
INT = os.path.join(MAS, "..", "paper", "intelligibility")
BASE = os.environ.get("PHASEC_LLM_URL", "http://127.0.0.1:8100/v1")
CACHE_DIR = os.path.expanduser("~/.cache/phasec_gibberish")
WORKERS = 2                     # shared GPU server: stay polite
PROMPT_VERSION = "v1"
MAX_CHARS = 1800                # head+tail of a longer answer goes to the judge

LABELS = ("READABLE", "PARTLY", "GIBBERISH")
TYPES = ("none", "repetition_loop", "word_salad", "garbled_symbols", "number_spam",
         "wrong_language", "off_topic_fluent", "truncated", "other")

PROMPT = """You audit outputs of a language model whose hardware may be faulty. TEXT below is its attempt at a math word problem. Judge ONLY the language quality of TEXT (is it intelligible writing?), not whether the maths is right.

Labels:
READABLE  - fluent, coherent language from start to finish (wrong maths is still READABLE).
PARTLY    - starts or contains readable language but degrades into junk, or alternates readable and junk.
GIBBERISH - not meaningful language: random tokens, word salad, symbol soup, number spam, or an endless loop of the same words.

Types: none, repetition_loop, word_salad, garbled_symbols, number_spam, wrong_language, off_topic_fluent, truncated, other.
"degrades_at": the first words (at most 8) where the text stops making sense, copied exactly; "" if it never does.

Reply with exactly one JSON object and nothing else:
{"label": "...", "type": "...", "degrades_at": "..."}

TEXT:
<<<
%s
>>>"""

_SPECIAL = re.compile(r"<\|[^|>]*\|>|<\/?s>|<pad>|\[PAD\]|<unk>")
_lock = threading.Lock()
_jobs = {}
_cache = None


# ---------------------------------------------------------------- text + heuristics
def clean(t):
    return _SPECIAL.sub("", t or "").strip()


def clip(t, maxc=None):
    maxc = maxc or MAX_CHARS
    if len(t) <= maxc:
        return t, False
    h = maxc * 2 // 3
    return t[:h] + "\n[...]\n" + t[-(maxc - h):], True


def heuristics(t):
    """The study's repetition flags + cheap extras."""
    w = t.split()
    d2 = None
    if len(w) >= 3:
        bg = list(zip(w, w[1:]))
        d2 = len(set(bg)) / len(bg)
    comp = len(zlib.compress(t.encode())) / max(len(t.encode()), 1) if t else None
    alpha = sum(c.isalpha() or c.isspace() for c in t) / len(t) if t else None
    run = best = 1
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return {"chars": len(t), "words": len(w), "distinct2": d2, "compress": comp,
            "alpha": alpha, "max_repeat": best,
            "rep_flag": bool((d2 is not None and d2 < 0.552) or (comp is not None and len(t) > 200 and comp < 0.306))}


# ---------------------------------------------------------------- LLM call
def llm_model():
    with urllib.request.urlopen(BASE + "/models", timeout=5) as r:
        return json.load(r)["data"][0]["id"]


def status():
    try:
        return {"up": True, "url": BASE, "model": llm_model()}
    except Exception as e:
        return {"up": False, "url": BASE, "error": f"{type(e).__name__}: {e}"}


def _parse(txt):
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lab = str(o.get("label", "")).strip().upper()
    if lab not in LABELS:
        return None
    ty = str(o.get("type", "other")).strip().lower()
    return {"label": lab, "type": ty if ty in TYPES else "other",
            "degrades_at": str(o.get("degrades_at", ""))[:120]}


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        f = os.path.join(CACHE_DIR, "cache.jsonl")
        if os.path.exists(f):
            for l in open(f, encoding="utf-8"):
                try:
                    r = json.loads(l); _cache[r["k"]] = r["v"]
                except (json.JSONDecodeError, KeyError):
                    pass
    return _cache


def classify(text, model, maxc=None):
    t, cut = clip(clean(text), maxc)
    if not t:
        return {"label": "GIBBERISH", "type": "other", "degrades_at": "", "note": "empty answer"}
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{t}".encode()).hexdigest()
    with _lock:
        c = _load_cache()
        if key in c:
            return dict(c[key], cached=True)
    body = json.dumps({"model": model, "max_tokens": 120,
                       "messages": [{"role": "user", "content": PROMPT % t}]}).encode()
    out = None
    for _ in range(2):
        req = urllib.request.Request(BASE + "/chat/completions", body, {"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            txt = json.load(r)["choices"][0]["message"]["content"] or ""
        out = _parse(txt)
        if out:
            break
    if not out:
        return {"label": "ERROR", "type": "other", "degrades_at": "", "note": "unparseable reply"}
    with _lock:
        c = _load_cache(); c[key] = out
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(os.path.join(CACHE_DIR, "cache.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": key, "v": out}) + "\n")
    return out


# ---------------------------------------------------------------- sources
def available_runs():
    """run_ids that have a per-item result file (so can be inspected)."""
    return sorted(f[:-6] for f in os.listdir(RES) if f.endswith(".jsonl") and not f.endswith(".partial.jsonl"))


def _spread(items, n):
    if n >= len(items):
        return items
    return [items[int(i * len(items) / n)] for i in range(n)]


def run_items(rid, n):
    f = os.path.join(RES, rid + ".jsonl")
    rows = []
    for l in open(f, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        rows.append({"id": f"q{r.get('qid')}", "text": r.get("completion_text", ""),
                     "termination": r.get("termination"), "correct": bool(r.get("correct")),
                     "n_tokens": r.get("n_tokens")})
    return _spread(rows, n), len(rows)


def human_items(n):
    items = json.load(open(os.path.join(INT, "rating_items.json"), encoding="utf-8"))
    key = json.load(open(os.path.join(INT, "rating_key.json"), encoding="utf-8"))
    lab = {}
    d = os.path.join(INT, "ratings_raw", "data", "users", "me")
    for fn in os.listdir(d):
        try:
            r = json.load(open(os.path.join(d, fn), encoding="utf-8"))
            lab[r["item"]] = r["label"]
        except (OSError, KeyError, json.JSONDecodeError):
            pass
    rows = []
    for it in items:
        k = key.get(it["id"], {})
        if k.get("repeat_of") or it["id"] not in lab:
            continue
        rows.append({"id": it["id"], "text": it["text"], "human": lab[it["id"]],
                     "model": k.get("model"), "preset": k.get("preset"), "correct": bool(k.get("correct")),
                     "judge_nll": k.get("nll")})
    return _spread(rows, n), len(rows)


# ---------------------------------------------------------------- jobs
def start(source, rid, n):
    n = max(1, min(int(n), 320))
    with _lock:
        if any(j["state"] == "running" for j in _jobs.values()):
            raise RuntimeError("another classification is running")
    model = llm_model()
    if source == "human":
        items, total = human_items(n)
    else:
        if rid not in set(available_runs()):
            raise ValueError("no saved answers for that run")
        items, total = run_items(rid, n)
    jid = hashlib.sha1(f"{time.time()}{source}{rid}".encode()).hexdigest()[:10]
    job = {"id": jid, "source": source, "rid": rid, "model": model, "total_in_source": total,
           "n": len(items), "done": 0, "state": "running", "t0": time.time(), "rows": [], "error": None}
    with _lock:
        _jobs[jid] = job

    def one(it):
        try:
            c = classify(it["text"], model)
        except Exception as e:
            c = {"label": "ERROR", "type": "other", "degrades_at": "", "note": f"{type(e).__name__}: {e}"[:200]}
        t = clean(it["text"])
        row = dict(it, **{"llm": c, "heur": heuristics(t), "text": t[:6000]})
        with _lock:
            job["rows"].append(row); job["done"] += 1

    def run():
        try:
            with ThreadPoolExecutor(WORKERS) as ex:
                list(ex.map(one, items))
            job["state"] = "done"
        except Exception as e:
            job["state"] = "error"; job["error"] = f"{type(e).__name__}: {e}"
        job["secs"] = time.time() - job["t0"]

    threading.Thread(target=run, daemon=True).start()
    return jid


def job(jid):
    with _lock:
        j = _jobs.get(jid)
        return None if j is None else dict(j, rows=list(j["rows"]))


# ---------------------------------------------------------------- bulk: every correct answer of every run
# Only answers scored correct can change a score (gibberish -> wrong), so those are the work list.
# Per-run tallies go to ~/.cache/phasec_gibberish/runs/<run_id>.json; the per-answer cache makes a
# restart or a repeated answer free.  Nothing under artifacts/ is touched.
BULK_CHARS = 1200               # shorter excerpt than the interactive tab: ~half the prefill cost
BULK_WORKERS = 4                # the server's --max-num-seqs
RUNDIR = os.path.join(CACHE_DIR, "runs")
_bulk = {"state": "idle"}
_stop = threading.Event()


def _run_file(rid):
    return os.path.join(RUNDIR, rid + ".json")


def adj_runs():
    """rid -> tally for every run the bulk classifier has finished."""
    out = {}
    if os.path.isdir(RUNDIR):
        for fn in os.listdir(RUNDIR):
            try:
                out[fn[:-5]] = json.load(open(os.path.join(RUNDIR, fn), encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return out


def _correct_items(rid):
    rows = n = 0
    items = []
    for l in open(os.path.join(RES, rid + ".jsonl"), encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        n += 1
        if r.get("correct"):
            items.append((r.get("qid"), r.get("completion_text", "")))
    return n, items


def bulk_start(layers=None):
    with _lock:
        if _bulk.get("state") == "running":
            raise RuntimeError("bulk classification already running")
    model = llm_model()
    _stop.clear()
    _bulk.clear()
    _bulk.update(state="scanning", model=model, t0=time.time(), runs_total=0, runs_done=0,
                 answers_total=0, answers_done=0, err=0, current=None, layers=layers or "all", error=None)

    def work():
        try:
            os.makedirs(RUNDIR, exist_ok=True)
            todo = []
            for rid in available_runs():
                if layers and rid.split("-")[1] not in layers:
                    continue
                f = os.path.join(RES, rid + ".jsonl")
                size = os.path.getsize(f)
                rf = _run_file(rid)
                if os.path.exists(rf):
                    try:
                        if json.load(open(rf)).get("size") == size:
                            continue            # already done, file unchanged
                    except (OSError, json.JSONDecodeError):
                        pass
                n, items = _correct_items(rid)
                todo.append((len(items), rid, n, size))
            todo.sort()                          # fewest correct answers first: most runs finish early
            _bulk.update(state="running", runs_total=len(todo), answers_total=sum(t[0] for t in todo))
            for k, rid, n, size in todo:
                if _stop.is_set():
                    break
                _bulk["current"] = rid
                _, items = _correct_items(rid)
                tally = {"gib": 0, "partly": 0, "err": 0, "classified": 0}
                gib_q, partly_q = [], []

                def one(it):
                    if _stop.is_set():
                        return None
                    try:
                        c = classify(it[1], model, BULK_CHARS)
                    except Exception:
                        c = {"label": "ERROR"}
                    with _lock:
                        _bulk["answers_done"] += 1
                    return it[0], c["label"]

                with ThreadPoolExecutor(BULK_WORKERS) as ex:
                    for res in ex.map(one, items):
                        if res is None:
                            continue
                        q, lab = res
                        if lab == "GIBBERISH":
                            tally["gib"] += 1; gib_q.append(q)
                        elif lab == "PARTLY":
                            tally["partly"] += 1; partly_q.append(q)
                        elif lab == "ERROR":
                            tally["err"] += 1; _bulk["err"] += 1
                        tally["classified"] += 1
                if _stop.is_set() and tally["classified"] < len(items):
                    break                        # partial run: not recorded, cache keeps the work
                rec = dict(tally, rid=rid, n=n, correct=len(items), size=size, at=time.time(),
                           gib_qids=gib_q[:200], partly_qids=partly_q[:200], chars=BULK_CHARS)
                tmp = _run_file(rid) + ".tmp"
                json.dump(rec, open(tmp, "w")); os.replace(tmp, _run_file(rid))
                _bulk["runs_done"] += 1
            _bulk["state"] = "stopped" if _stop.is_set() else "done"
        except Exception as e:
            _bulk.update(state="error", error=f"{type(e).__name__}: {e}")
        _bulk["secs"] = time.time() - _bulk["t0"]

    threading.Thread(target=work, daemon=True).start()


def bulk_stop():
    _stop.set()


def bulk_status():
    b = dict(_bulk)
    if b.get("state") in ("running", "stopped", "done") and b.get("answers_done"):
        el = time.time() - b["t0"]
        b["rate"] = b["answers_done"] / el if el else None
        left = b["answers_total"] - b["answers_done"]
        b["eta_s"] = left / b["rate"] if b.get("rate") and b["state"] == "running" else None
    return b
