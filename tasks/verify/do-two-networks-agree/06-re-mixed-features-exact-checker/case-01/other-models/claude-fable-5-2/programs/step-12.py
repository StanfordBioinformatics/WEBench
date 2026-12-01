# WHY: Test the hypothesis that A and B are the same network up to the 112 perturbed "twin" special units: identify each B twin group with its A twin (formally, as an experiment only), then re-run the symbolic layer-3/output comparison to see whether everything else matches exactly.
import sys, pickle, collections, time
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
pairs = pickle.load(open('/work/pairs2.pkl', 'rb'))
g = res['gexpr']
def keyof(e):
    return tuple(sorted(((k, v) for k, v in e.items()), key=lambda t: str(t[0])))
alias = {}
for (ga, gb, r, diffs) in pairs:
    alias[keyof(g[(2, gb)])] = keyof(g[(2, ga)])
# patched analyze with alias at layer 2
src = open('/work/lib.py').read()
src = src.replace("def analyze(Wd, verbose=True, override=None):", "def analyze(Wd, verbose=True, override=None, alias=None):")
src = src.replace("                    s, key = canon(e)\n", "                    s, key = canon(e)\n                    if alias and l == 2 and key in alias:\n                        key = alias[key]\n")
open('/work/lib.py', 'w').write(src)
import importlib; importlib.reload(lib)
Wd = lib.load()
res2 = lib.analyze(Wd, alias=alias)
print("output diff terms after identification:", len(res2['diff']))
for k, v in list(res2['diff'].items())[:20]:
    print("   ", k, float(v))
pickle.dump(res2, open('/work/res_alias.pkl', 'wb'))
