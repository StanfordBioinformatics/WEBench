# WHY: Correct a norm-expression error and finish the previously specified weight decompositions.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
p="/work/weight_templates.py"
s=open(p).read().replace("np.linalg.norm(K,axis=(1,2,3),keepdims=True)**2",
                        "np.sum(K*K,axis=(1,2,3),keepdims=True)")
open(p,"w").write(s)
sys.path.insert(0,"/work")
from weight_templates import decoder
out={}
for mode,center,ridge in [("transpose",True,.1),("norm",False,.1),("inverse",False,1.),("inverse",True,1.),("inverse",False,.1)]:
    label=f"{mode}_{center}_{ridge}"
    D,H=decoder(W,mode,center,ridge)
    out[label]=D
    np.savez(f"/work/template_{label}.npz",D=D,**{f"h{i}":v for i,v in H.items()})
    C=D.mean((2,3)); C-=C.mean(0); C/=np.sqrt((C*C).mean())
    print(label,"relative RGB\n",np.round(C,2))
np.savez("/work/template_variants.npz",**out)
D=out["inverse_False_1.0"]
chars=" .:-=+*#%@"
for u in range(12):
    T=gaussian_filter(D[u].mean(0),2)[::4,::4]
    T=(T-T.min())/(T.max()-T.min()+1e-12)
    print("UNIT",u)
    for row in T: print("".join(chars[min(9,int(x*10))]*2 for x in row))
