# WHY: Inspect exact cancellation structure and identify second-layer rows suitable for global LP certification.
import numpy as np, collections
z=np.load("/work/weights.npz"); r=np.load("/work/reduced.npz"); s=np.load("/work/reduced2.npz")
V=z["W2"]; w=z["W3"].ravel(); C=r["C"]; L=r["L"]; gid=r["gid"]; fac=r["factors"]; F=r["F"]
groups=[np.where(gid==g)[0] for g in range(C.shape[1])]
print("opposite orientation groups",sum(np.any(fac[g]>0) and np.any(fac[g]<0) for g in groups))
print("W1 abs nonzero quantiles",np.quantile(abs(z["W1"][z["W1"]!=0]),[0,.1,.5,.9,1]))
print("W2 abs nonzero quantiles",np.quantile(abs(V[V!=0]),[0,.1,.5,.9,.99,1]))
print("C abs nonzero quantiles",np.quantile(abs(C[C!=0]),[0,.1,.5,.9,.99,1]))
print("W3",np.unique(w,return_counts=True))
special=np.where((C>0).sum(axis=1)<=4)[0]
print("special rows",special.tolist())
print("special b2",z["b2"][special])
# Canonical basis using an existing first-layer orientation and scale.
reps=np.array([g[0] for g in groups]); fn=fac[reps]
Cn=C/abs(fn)[None,:]
Ln=L.copy()
for g in range(len(groups)):
    if fn[g]<0: Ln-=C[:,g,None]*r["P"][g]
Pn=F[reps]
print("normalized affine coeff ranges",Ln[:,:12].min(),Ln[:,:12].max())
print("normalized affine nonzero",np.count_nonzero(Ln[:,:12]),"bias range",Ln[:,-1].min(),Ln[:,-1].max())
print("normalized C quantiles",np.quantile(abs(Cn[Cn!=0]),[0,.1,.5,.9,.99,1]))
cancel=[]; almost=[]
for inds in groups:
    for a in inds:
        for b in inds:
            if a>=b or fac[a]*fac[b]<=0: continue
            diff=V[:,a]*abs(fac[a])+V[:,b]*abs(fac[b])
            nz=np.flatnonzero(diff)
            if not len(nz): cancel.append((int(a),int(b)))
            if len(nz)<=20: almost.append((int(a),int(b),nz.tolist()))
print("exact raw first pairs",len(cancel),cancel[:100])
print("near raw first pairs",len(almost),almost[:50])
t=w@V
print("wW2 zero columns",np.flatnonzero(t==0).tolist())
np.savez("/work/basis.npz",Pn=Pn,Cn=Cn,Ln=Ln,reps=reps,special=special)
