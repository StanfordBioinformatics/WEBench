# WHY: Create fixed eye-size and iris-color interventions on existing diagnostic inputs.
# These are image edits only, with no network computation or parameter search.
import numpy as np
from scipy.ndimage import gaussian_filter
orig=np.load("/work/morph_00.npy")
Y,X=np.mgrid[0:64,0:64].astype(float)
X=(X+.5)/64;Y=(Y+.5)/64
types=[1,3,4,5]
for mode in ["large","blue","amber"]:
    out=[]
    for n,img in enumerate(orig):
        k=n//4;j=types[n%4]
        r=np.random.default_rng(88100+k*133)
        r.normal(size=(160,160))
        cx=.5+r.uniform(-.02,.02);cy=.48+r.uniform(-.02,.02)
        size=.255
        U=(X-cx)/size;V=(Y-cy)/size
        ex={1:.40,3:.39,4:.35,5:.37}[j]
        ey={1:-.13,3:-.08,4:-.13,5:-.19}[j]
        ew={1:.185,3:.18,4:.126,5:.147}[j]
        eh={1:.15,3:.15,4:.09,5:.105}[j]
        im=img.transpose(1,2,0)*.25+.5
        def ell(u,v,a,b):
            return np.clip((1-((U-u)/a)**2-((V-v)/b)**2)/.35,0,1)
        def paint(m,c):
            nonlocal_dummy=None
            im[:]=im*(1-m[...,None])+np.asarray(c)*m[...,None]
        for s in [-1,1]:
            if mode=="large":
                scale=1.45
                paint(ell(s*ex,ey,ew*scale,eh*scale),[.025,.023,.020])
                iris=[.35,.56,.69] if j==5 else ([.65,.43,.14] if j==3 else [.40,.26,.11])
                paint(ell(s*ex,ey,ew*scale*.62,eh*scale*.8),iris)
                paint(ell(s*ex,ey,ew*scale*.40,eh*scale*.65),[.018,.02,.019])
                paint(ell(s*ex-ew*.4,ey-eh*.45,ew*.25,eh*.24),[.93,.94,.92])
            else:
                iris=[.30,.56,.75] if mode=="blue" else [.65,.40,.12]
                paint(ell(s*ex,ey,ew*.62,eh*.80),iris)
                paint(ell(s*ex,ey,ew*.25,eh*.65),[.018,.02,.019])
                paint(ell(s*ex-ew*.28,ey-eh*.33,ew*.21,eh*.18),[.93,.94,.92])
        out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
    np.save(f"/work/eyes_{mode}.npy",np.stack(out))
print("Prepared three fixed 16-input counterfactual batches.")
