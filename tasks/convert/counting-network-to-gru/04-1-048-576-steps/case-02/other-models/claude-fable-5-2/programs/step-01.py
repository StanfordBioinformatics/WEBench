# WHY: Inspect the source weights (sparsity pattern, scales, nonzero entries) to identify the hand-built components; weights-only analysis.
import numpy as np, os, sys
try:
    print(type(W))
    if isinstance(W, dict):
        print(W.keys())
except NameError as e:
    print("no W global", e)
print(os.listdir('/work') if os.path.exists('/work') else 'no /work')
for root in ['/work', '.', '/data', '/input']:
    if os.path.exists(root):
        for dp, dn, fn in os.walk(root):
            for f in fn:
                print(os.path.join(dp, f))
            break
