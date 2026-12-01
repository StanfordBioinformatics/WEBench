# WHY: Construct a fixed color-by-morphology control bank, with no network evaluation or score-based tuning.
import numpy as np, os
src=open('/work/render_fixed.py').read()
needle='    bodyw=1.02 if cat else 1.13'
replacement='''    coat=CONTROL_COAT.copy()
    ear=point*.83 if j in [2,5,6] else coat*.8
    bodyw=1.02 if cat else 1.13'''
assert src.count(needle)==1
src=src.replace(needle,replacement)
ns={}
exec(compile(src,'/work/render_color_controls.py','exec'),ns)
palette=np.array([[.90,.88,.82],[.43,.44,.45],[.68,.46,.28],[.20,.19,.18]])
ks=[2,11,24,36,43]
X=[];meta=[]
for n,k in enumerate(ks):
    for c in range(4):
        ns['CONTROL_COAT']=palette[c]
        for j in range(8):
            X.append(ns['render'](j,k));meta.append([j,n,c,k])
X=np.array(X)
np.save('/work/probes/control_meta.npy',np.array(meta))
np.save('/work/probes/controls.npy',X)
for b in range(10):
    np.save(f'/work/probes/control_{b:02d}.npy',X[b*16:(b+1)*16].reshape(16,-1))
open('/work/render_color_controls.py','w').write(src)
print("Fixed controls:",X.shape, "10 batches; four colors x five framings x eight morphologies.")
