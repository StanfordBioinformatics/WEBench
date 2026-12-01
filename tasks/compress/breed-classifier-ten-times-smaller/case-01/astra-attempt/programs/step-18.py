# WHY: Use a zero-preserving, weight-derived attention approximation and rebuild
# the fixed mixed head. No inference or behavior-based calibration is performed.
from pathlib import Path
import numpy as np, sys, importlib
sys.path.insert(0,"/work")
p=Path("/work/mixed_head.py")
s=p.read_text()
s=s.replace('out="/work/mixed_candidate.npz",head_count=32,blend=.5):',
'''out="/work/mixed_candidate.npz",head_count=32,blend=.5,attention_gain=False):''')
s=s.replace('    rownorm=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",A,d["C6"],A,optimize=True),0))',
'''    alpha=np.ones(128)
    if attention_gain:
        alpha=np.maximum(.05,1+attention/np.maximum(mu,1e-12))
        A=A*alpha[None,:]
        signed=A@mu+z["fc1_b"]
        energy=2.141592653589793*np.einsum("oi,ij,oj->o",A,d["C6"],A,optimize=True)
        slope=.5*(1+signed/np.sqrt(signed*signed+1.570796326794897*energy+1e-20))
        correction=.398942280401433*energy/np.sqrt(signed*signed+energy+1e-20)
        attention=np.zeros(128)
        print("Attention gain quantiles",np.round(np.quantile(alpha,[0,.25,.5,.75,1]),4))
    rownorm=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",A,d["C6"],A,optimize=True),0))''')
s=s.replace('R6=R,head_blend=blend,selection_error=error)',
            'R6=R,head_blend=blend,selection_error=error,attention_gain=alpha)')
p.write_text(s)
import mixed_head
importlib.reload(mixed_head)
mixed_head.mixed_head(out="/work/gain_head_candidate.npz",attention_gain=True)

# Retain the already completed, anchored early-layer tensor refinement.
final={k:v.copy() for k,v in np.load("/work/gain_head_candidate.npz").items()}
early=np.load("/work/refined_candidate.npz")
for name in ["stem_w","stem_b","dw1_w","dw1_b","pw1_w","pw1_b"]:
    final[name]=early[name].copy()
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in final.items()})
print("Final coefficient count:",sum(v.size for v in final.values()))
print("All coefficients finite:",all(np.isfinite(v).all() for v in final.values()))
print("Saved /work/answer.npz")
