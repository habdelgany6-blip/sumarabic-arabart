import collections, random, re, unicodedata
_D = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_P = re.compile(r"[^\w\s\u0600-\u06FF]+", re.UNICODE)
_DG = {ord(c): ord("0")+i for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DG.update({ord(c): ord("0")+i for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})
def normalize_ar(t):
    if not t: return ""
    s = unicodedata.normalize("NFKC", t).lower()
    s = _D.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = s.translate(_DG); s = _P.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()
_PRE = ["وال","بال","كال","فال","لل","ال","و","ف","ب","ك","ل"]
_SUF = ["ها","ان","ات","ون","ين","يه","ه","ة","ي","نا","كم","هم","ك","ن"]
def light_stem(w):
    if len(w) <= 3: return w
    for p in _PRE:
        if w.startswith(p) and len(w)-len(p) >= 3: w = w[len(p):]; break
    for s in _SUF:
        if w.endswith(s) and len(w)-len(s) >= 3: w = w[:-len(s)]; break
    return w
def tokenize(t, mode="whitespace"):
    toks = normalize_ar(t).split()
    return toks if mode == "whitespace" else [light_stem(x) for x in toks]
def _ng(t, n): return collections.Counter(tuple(t[i:i+n]) for i in range(len(t)-n+1))
def _prf(o, np_, nr):
    p = o/np_ if np_ else 0.0; r = o/nr if nr else 0.0
    return p, r, (2*p*r/(p+r) if p+r > 0 else 0.0)
def rouge_n(p, r, n):
    if len(p) < n or len(r) < n: return 0.0, 0.0, 0.0
    pn, rn = _ng(p, n), _ng(r, n)
    o = sum(min(c, rn[g]) for g, c in pn.items() if g in rn)
    return _prf(o, sum(pn.values()), sum(rn.values()))
def _lcs(a, b):
    if not a or not b: return 0
    prev = [0]*(len(b)+1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j-1]+1 if x == y else max(prev[j], cur[j-1]))
        prev = cur
    return prev[-1]
def rouge_l(p, r):
    if not p or not r: return 0.0, 0.0, 0.0
    return _prf(_lcs(p, r), len(p), len(r))
def score_pair(pred, ref, mode="whitespace"):
    p, r = tokenize(pred, mode), tokenize(ref, mode)
    out = {}
    for name, (pr, rc, f) in (("rouge1", rouge_n(p, r, 1)), ("rouge2", rouge_n(p, r, 2)), ("rougeL", rouge_l(p, r))):
        out[name] = {"p": pr, "r": rc, "f": f}
    return out
def _pct(v, q):
    k = (len(v)-1)*q/100.0; lo = int(k); hi = min(lo+1, len(v)-1)
    return v[lo] + (v[hi]-v[lo])*(k-lo)
def evaluate(preds, refs, mode="whitespace", n_boot=1000, seed=42):
    per = [score_pair(p, r, mode) for p, r in zip(preds, refs)]
    n = len(per); res = {"n": n, "tokenisation": mode}
    for m in ("rouge1", "rouge2", "rougeL"):
        fs = [x[m]["f"] for x in per]; rng = random.Random(seed); boot = []
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            boot.append(sum(fs[i] for i in idx)/n)
        boot.sort()
        res[m] = {"f": round(100*sum(fs)/n, 2),
                  "ci_low": round(100*_pct(boot, 2.5), 2), "ci_high": round(100*_pct(boot, 97.5), 2)}
    return res


def paired_bootstrap(preds, base_preds, refs, mode="whitespace", n_boot=1000, seed=42):
    """Bootstrap the per-row difference (model minus baseline) on the same rows."""
    pm = [score_pair(p, r, mode) for p, r in zip(preds, refs)]
    pb = [score_pair(p, r, mode) for p, r in zip(base_preds, refs)]
    n = len(refs)
    out = {}
    for m in ("rouge1", "rouge2", "rougeL"):
        fm = [x[m]["f"] for x in pm]
        fb = [x[m]["f"] for x in pb]
        rng = random.Random(seed)
        boot = []
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            boot.append(sum(fm[j] - fb[j] for j in idx) / n)
        boot.sort()
        out[m] = {"delta": round(100 * (sum(fm) - sum(fb)) / n, 2),
                  "ci_low": round(100 * _pct(boot, 2.5), 2),
                  "ci_high": round(100 * _pct(boot, 97.5), 2),
                  "p_delta_le_0": round(sum(1 for d in boot if d <= 0) / len(boot), 4)}
    return out
