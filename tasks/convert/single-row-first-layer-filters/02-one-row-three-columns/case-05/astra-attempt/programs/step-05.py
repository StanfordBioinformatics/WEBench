# WHY: Compare closed-form, weight-only norm corrections while preserving each RGB DC sum.
import numpy as np
z=np.load("/work/source_weights.npz")
p=np.load("/work/prior_projection.npz")
w=z["conv1_w"].reshape(32,45)
k=p["proj"]
dc=p["dc"]
cov=p["cov"]; V=p["V"]
base=np.repeat(dc[:,:,None]/3,3,axis=2).reshape(32,9)
ac=k-base
base_s=np.repeat(dc[:,:,None]/15,15,axis=2).reshape(32,45)
ac_s=w-base_s
norm2=lambda a,S:np.einsum("ij,jk,ik->i",a,S,a)
vs=norm2(w,cov)
vb=norm2(base,V)
va=norm2(ac,V)
vba=np.einsum("ij,jk,ik->i",base,V,ac)
gain_ac=np.sqrt(norm2(ac_s,cov)/np.maximum(va,1e-20))
disc=vba*vba+va*(vs-vb)
gain_total=np.ones(32)
for i in range(32):
    if disc[i]>=0:
        roots=[(-vba[i]+np.sqrt(disc[i]))/va[i],(-vba[i]-np.sqrt(disc[i]))/va[i]]
        positive=[r for r in roots if r>=0]
        gain_total[i]=min(positive,key=lambda r:abs(r-1)) if positive else 1.
    else:
        # If the source norm is unreachable with fixed DC, use the minimum-norm point.
        gain_total[i]=max(0.,-vba[i]/va[i])
gain_full=np.sqrt(vs/p["vt"])
print("channel | full gain | AC-energy gain | total-energy AC gain | target/source std (AC-energy rule)")
for i in range(32):
    ka=base[i]+gain_ac[i]*ac[i]
    print(i,*np.round([gain_full[i],gain_ac[i],gain_total[i],
                      np.sqrt(ka@V@ka/vs[i])],3))
for name,kk in [
    ("project",k),
    ("norm_dc",base+gain_total[:,None]*ac),
    ("norm_ac",base+gain_ac[:,None]*ac)
]:
    out=kk.reshape(32,3,1,3)
    np.savez("/work/"+name+".npz",conv1_w=out.astype(np.float64),conv1_b=z["conv1_b"].astype(np.float64))
    G=kk@V@kk.T
    GS=w@cov@w.T
    cp=np.einsum("ij,ij->i",w@p["cross"],kk)
    corr=cp/np.sqrt(np.diag(G)*np.diag(GS))
    print("\n",name,"max weight",abs(kk).max(),"DC error",abs(out.sum(axis=(2,3))-dc).max(),
          "norm ratios",np.round(np.sqrt(np.diag(G)/np.diag(GS)),3))
    print("weighted-kernel correlations:",np.round(corr,3))
np.savez("/work/norm_design.npz",base=base,ac=ac,gain_ac=gain_ac,gain_total=gain_total,
         gain_full=gain_full)
