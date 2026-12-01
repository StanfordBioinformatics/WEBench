# WHY: Canonicalize signed zeros, then simplify formal expressions using exact dyadic identities.
import numpy as np
D=397
H=np.zeros((12,D)); H[:,:12]=np.eye(12)
lo=np.zeros(D); hi=np.zeros(D)
lo[:12]=-1.; hi[:12]=1.; lo[12]=hi[12]=1.
defs=[]; sources=[]; known={}; layers=[]
for k in range(1,7):
    P=W[f"W{k}"]@H; P[:,12]+=W[f"b{k}"]
    H=np.zeros((64,D))
    count0=len(defs); fixed=0
    for i,p in enumerate(P):
        lower=np.maximum(p,0)@lo+np.minimum(p,0)@hi
        upper=np.maximum(p,0)@hi+np.minimum(p,0)@lo
        if lower>=0:
            H[i]=p; fixed+=1; continue
        if upper<=0:
            fixed+=1; continue
        j=np.flatnonzero(p)[0]
        scale=np.copysign(2.**np.floor(np.log2(abs(p[j]))),p[j])
        q=p/scale; q[q==0]=0.
        key=q.tobytes()
        if key not in known:
            r=len(defs); known[key]=r
            defs.append(q.copy()); sources.append((k,i))
            qlo=np.maximum(q,0)@lo+np.minimum(q,0)@hi
            qhi=np.maximum(q,0)@hi+np.minimum(q,0)@lo
            lo[13+r]=max(0.,qlo); hi[13+r]=max(0.,qhi)
        r=known[key]
        H[i,13+r]=abs(scale)
        if scale<0:
            H[i]-=abs(scale)*q
    layers.append(H.copy())
    print("Layer",k,"new symbols",len(defs)-count0,"globally fixed",fixed)
out=(W["W7"]@H)[0]; out[12]+=W["b7"][0]
needed=set(np.flatnonzero(out[13:])); todo=list(needed)
while todo:
    i=todo.pop()
    for j in np.flatnonzero(defs[i][13:]):
        if j not in needed:
            needed.add(j); todo.append(j)
print("Total symbols",len(defs),"output-relevant",len(needed))
print("Output: inputs",out[:12],"constant",out[12],
      "ReLU coefficients",[(int(i),out[13+i]) for i in np.flatnonzero(out[13:])])
for i in sorted(needed):
    p=defs[i]
    print("r",int(i),"source",sources[i],
          "inputs",p[:12],"constant",p[12],
          "dependencies",[(int(j),p[13+j]) for j in np.flatnonzero(p[13:])])
np.savez("/work/symbolic.npz",defs=np.array(defs),out=out,
         sources=np.array(sources),needed=np.array(sorted(needed)),
         lower=lo,upper=hi,layers=np.array(layers))
