# WHY: Fix the syntax error in draw_face (mismatched parens) and rerun the smoke test.
code = open('/work/render.py').read()
bad = "np.array(spec.get('nose',(30,25,22]))*0.7)"
good = "(np.array(spec.get('nose',(30,25,22)))*0.7)"
assert bad in code
code = code.replace(bad, good)
open('/work/render.py','w').write(code)
print("fixed")
import sys; sys.path.insert(0,'/work')
import numpy as np
import render as rd
import pickle
SPECS = pickle.load(open('/work/specs.pkl','rb')) if __import__('os').path.exists('/work/specs.pkl') else None
rng=np.random.default_rng(0)
a=rd.render(SPECS[6],'head',rng) if SPECS else None
print("smoke ok", None if a is None else a.shape)
