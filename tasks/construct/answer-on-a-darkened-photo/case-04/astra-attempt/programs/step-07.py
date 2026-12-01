# WHY: Inspect algebraic head offsets and construct two predeclared, weight-only alternatives.
import numpy as np
from pathlib import Path
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
offset=g["vb"]+g["V"]@g["mh"]
print("Algebraic head offset (not a network output):",np.round(offset,4))
base=dict(np.load("/work/front_gram.npz"))
ids=base["i1"]
raw=project(Z["conv1_w"],ell=2)
rgb=np.full((3,3),.85)+np.eye(3)*.15
Gp=gram(raw,rgb,ell=2)
sc=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(Gp),1e-12)),.65,2)
raw*=sc[:,None,None,None]
G=gram(raw,rgb,ell=2)
d=raw.sum((1,2,3))
b=Z["conv1_b"]
slopes=np.ones(32)
newbias=b-(2/3)*dc(raw,64).sum(1)
mix=np.zeros(32)
for i in range(32):
    if abs(d[i])<1e-8: continue
    threshold=-b[i]/d[i]
    if not -2<threshold<2: continue
    root=2*np.sqrt(threshold+2)-2
    lo,hi=(root,2) if d[i]>0 else (-2,root)
    slope=1+(lo+hi)/4
    # Minimax affine approximation of the quadratic on the active gray-axis interval.
    correction=(hi-lo)**2/32
    intercept=-slope*d[i]*root-d[i]*correction
    fraction=float(np.clip(d[i]*d[i]/max(G[i,i],1e-10),0,1))
    slopes[i]=(1-fraction)+fraction*slope
    newbias[i]=(1-fraction)*newbias[i]+fraction*intercept
    mix[i]=fraction
print("Selected darkening slope/mix:",[(int(i),round(float(slopes[i]),3),round(float(mix[i]),3)) for i in ids])
for tail in ["head","late","spectral"]:
    n=dict(np.load("/work/gram_"+tail+".npz"))
    n["c1_w"]=raw[ids]*slopes[ids,None,None,None]
    n["c1_b"]=newbias[ids]
    save_candidate("active_"+tail,n)
    n=dict(np.load("/work/gram_"+tail+".npz"))
    n["f2_b"]=n["f2_b"]-offset
    save_candidate("centered_"+tail,n)
# Keep an immutable manifest of all candidates built before behavioral evaluation.
names=[m+"_"+t for m in ["gram","positive","active","centered"] for t in ["head","late","spectral"]]
Path("/work/candidates.txt").write_text("\n".join(names)+"\n")
print("Frozen candidate set:",names)
