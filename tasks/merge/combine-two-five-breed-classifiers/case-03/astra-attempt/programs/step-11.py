# WHY: Preserve exact weight matches and limit reconstruction changes relative to the original weight mismatch.
from pathlib import Path
p=Path("/work/weight_merge.py")
text=p.read_text()
start=text.index("def simplex_projection(")
end=text.index("\ndef refine_map(",start)
text=text[:start]+r'''def simplex_projection(V,mass):
    mass=np.broadcast_to(np.asarray(mass), (len(V),))
    out=np.zeros_like(V)
    ids=np.flatnonzero(mass>1e-15)
    if not len(ids):return out
    sv=np.sort(V[ids],axis=1)[:,::-1]
    css=np.cumsum(sv,axis=1)-mass[ids,None]
    idx=np.arange(1,V.shape[1]+1)
    ok=sv-css/idx>0
    rho=ok.sum(1)-1
    theta=css[np.arange(len(ids)),rho]/(rho+1)
    out[ids]=np.maximum(V[ids]-theta[:,None],0)
    return out
''' + text[end:]
text=text.replace("    lower=(1-cap)*P0\n    H=",
r'''    initial_residual=U-P0@C
    initial_distance=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",initial_residual,M,initial_residual),0))
    rowcap=np.minimum(cap,.5*initial_distance)
    rowcap[initial_distance<1e-8]=0.
    lower=(1-rowcap[:,None])*P0
    H=''')
text=text.replace("simplex_projection(Y-grad/lips-lower,cap)",
                  "simplex_projection(Y-grad/lips-lower,rowcap)")
text=text.replace('"iterations":it+1}',
                  '"iterations":it+1,"exact_matches_locked":int(np.count_nonzero(rowcap==0))}')
p.write_text(text)
import numpy as np,sys,json,time
sys.path.insert(0,"/work")
from weight_merge import build_balanced
t=time.time()
out,records,details=build_balanced(np.load("/work/sources.npz"))
np.savez("/work/identity_preserving_merge.npz",**out)
np.savez("/work/identity_preserving_details.npz",**details)
Path("/work/identity_preserving_stats.json").write_text(json.dumps(records,indent=2))
for layer,stats in records:
    print(layer,"balance",stats["balance"],"correction",stats["correction"])
print("seconds",time.time()-t)
