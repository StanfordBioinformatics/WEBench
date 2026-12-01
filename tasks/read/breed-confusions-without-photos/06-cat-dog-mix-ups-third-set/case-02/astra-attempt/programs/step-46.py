# WHY: Summarize fixed shape-control outputs and construct an independent, nonadaptive 2-D shape control; no fitting or output-driven input optimization.
import numpy as np
from pathlib import Path
z=[]
for p in range(33,37):
    q=np.load(f'/work/pass_{p}.npz');z.append(q[q.files[0]])
z=np.concatenate(z).reshape(16,4,8)
delta=z[:,:2].mean(1)-z[:,2:].mean(1)
print('Mean cat-minus-dog logits:',np.round(delta.mean(0),3))
for a,b in [(0,2),(1,3),(5,4),(6,7)]:
    d=delta[:,a]-delta[:,b]
    print('Pair',a,b,'cat-minus-dog contrast mean',round(d.mean(),4),
          'positive conditions',int((d>0).sum()),'of',len(d),
          'by palette',np.round(d.reshape(4,4).mean(0),3))
np.save('/work/shape_contrasts.npy',delta)
code=Path('/work/render_fixed.py').read_text()
code=code.replace('47119+10000*kind+100*j+v','99119+10000*kind+v')
code=code.replace('base=np.array(palettes[j][v%4])',
                  'base=np.array([[.61,.42,.26],[.24,.23,.21],[.58,.58,.54],[.82,.80,.74]][v%4])')
code=code.replace('if j in [3,4,6]:','if False:')
code=code.replace('if j==7:\n        stripes=','if False:\n        stripes=')
code=code.replace('if j in [1,2]:\n        saddle=','if False:\n        saddle=')
code=code.replace('if j==0:\n        coat*=','if True:\n        coat*=')
code=code.replace('if j==7:\n                ellipse(0,.57','if False:\n                ellipse(0,.57')
code=code.replace('if j!=0:\n                for side','if False:\n                for side')
code=code.replace("white if j in [1,2,6] else None","None")
code=code.replace("ec=base if j!=6 else (base*.15 if v%3 else np.array([.43,.27,.16]))","ec=base")
code=code.replace("headcol=base if j!=6 else (ec if v%2 else white)","headcol=base")
code=code.replace("if j in [1,2,6] and v%4!=3:","if False:")
code=code.replace("muzz=white if j in [1,2,6] else base*.84","muzz=np.minimum(1,base*.5+np.array([.40,.39,.34]))")
ns={};exec(code,ns)
a=[];m=[]
for v in range(8):
    for j in [0,7,1,2]:
        a.append(ns['render'](j,v,0).reshape(-1));m.append((j,v))
a=np.stack(a)
for b in range(2):np.save(f'/work/shape2d_{b:02d}.npy',a[b*16:(b+1)*16])
np.save('/work/shape2d_meta.npy',np.array(m))
Path('/work/render_shape2d_fixed.py').write_text(code)
print('Independent shape controls:',a.shape)
