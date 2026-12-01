# WHY: Build fixed, color-controlled cat/dog geometry probes by removing breed-specific coat differences; no network outputs are used in construction.
import numpy as np
from pathlib import Path
code=Path('/work/render3d_fixed.py').read_text()
code=code.replace('604100+100*j+v','854100+v')
code=code.replace("base=np.array(palettes[j][v%len(palettes[j])])",
                  "base=np.array([[.61,.42,.26],[.24,.23,.21],[.58,.58,.54],[.82,.80,.74]][v%4])")
code=code.replace('if j in [3,4,6]:','if False:')
code=code.replace('if j==7:\n        bands=', 'if False:\n        bands=')
code=code.replace('if j in [1,2]:\n        body=', 'if False:\n        body=')
code=code.replace('if j==5 and v%7 in [4,5]:','if False:')
code=code.replace('longcoat=j in [5,6,7]','longcoat=False')
code=code.replace("ec=base if j!=6 else (base*.15 if v%3 else np.array([.40,.27,.17]))", "ec=base")
code=code.replace("mc=(base*.45+white*.55) if cat else (white if j in [1,2,6] else base*.87)", "mc=base*.45+white*.55")
code=code.replace("mc=white if j in [1,2,6] or (j==7 and v%3!=2) else base", "mc=base")
code=code.replace("[.075,.058,.049] if j not in [0,3,4,7] else [.30,.17,.15]", "[.075,.058,.049]")
code=code.replace("[.39,.44,.20] if j in [0,4] else [.47,.36,.15] if j in [3,7] else [.22,.13,.065]", "[.37,.29,.14]")
ns={};exec(code,ns)
a=[];meta=[]
for v in range(16):
    for shape in [0,7,1,2]:
        a.append(ns['photo'](shape,v).reshape(-1));meta.append((shape,v))
a=np.stack(a)
for b in range(4):np.save(f'/work/shape_{b:02d}.npy',a[b*16:(b+1)*16])
np.save('/work/shape_meta.npy',np.array(meta))
Path('/work/render_shape_fixed.py').write_text(code)
print('Controlled geometry inputs:',a.shape,'shape order cat, cat, dog, dog.')
