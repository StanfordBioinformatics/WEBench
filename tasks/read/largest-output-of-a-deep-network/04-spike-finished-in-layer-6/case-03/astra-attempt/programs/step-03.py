# WHY: Refine the global symbolic reduction and inspect its relevant dependency graph.
# This is algebra on weights, not evaluation of the network at any point.
import numpy as np, pickle
from pathlib import Path
code=Path('/work/symbolic.py').read_text()
code=code.replace('cache[key] = j', 'cache[key] = (j, int(np.sign(scale)))')
code=code.replace('tl,tu = bounds(t)', 't = int(np.sign(scale))*t\n                    tl,tu = bounds(t)')
code=code.replace('j = cache[key]\n                q', 'j, orientation = cache[key]\n                _, t, _ = canonical(p)\n                t = orientation*t\n                scale = scale*orientation\n                q')
Path('/work/symbolic2.py').write_text(code)
exec(code)
m=simplify(W)

# Prune to the exact symbolic ancestors of the output.
used=set(int(j) for j in np.flatnonzero(m['output'][1:]) if j>=12)
byid={a['index']:a for a in m['atoms']}
todo=list(used)
while todo:
    j=todo.pop()
    for i in np.flatnonzero(byid[j]['form'][1:]):
        i=int(i)
        if i>=12 and i not in used:
            used.add(i); todo.append(i)
m['used']=sorted(used)
with open('/work/symbolic2.pkl','wb') as f: pickle.dump(m,f)
print("Relevant atoms:",len(used))
print("OUTPUT:",describe(m['output']))
for a in m['atoms']:
    if a['index'] in used and a['layer']>=3:
        print(f"r{a['index']-12} L{a['layer']} U{a['unit']}: relu({describe(a['form'])})")
print("W7:", W["W7"])
