# WHY: Assemble the final rank-bounded factors and verify that they reconstruct the intended weight edits.
import numpy as np
np.set_printoptions(precision=4,linewidth=170,suppress=True)
exec(open('/work/refine.py').read())
t=.78*solve(.55)
qa=calc(t)
Y,H=geom(qa,l)
live=diag['live']
ok=live>.75
z=J@l@qa
z-=z.mean(1,keepdims=True)
nv=np.linalg.norm((z@uc[:,:15])/(sf[:15]**1.4+.35),axis=1)
kappa=np.clip((np.median(nv[N])/nv)**.18,.93,1.12)
kappa[N]=1.
nl=l.copy()
av=l.mean(0)
for c in np.r_[D,np.unique(R)]:
    nl[c]+=(kappa[c]-1)*(l[c]-av)*live
# Use the self-aligned coefficient envelope as a secondary amplitude estimate.
selfsets=[(H[c]>=np.quantile(H[c,ok],.8)) & ok for c in range(12)]
ref=np.mean([nl[c,selfsets[c]].mean() for c in N])
amps=np.zeros(12)
for key in [[3,2,8,10],[6,5,9,11]]:
    for c in key:
        oth=[s for s in key if s!=c]
        other=H[oth].T
        u=H[c]-.26*other@np.linalg.solve(other.T@other+18*np.eye(len(oth)),other.T@H[c])
        u=np.clip(std(u,0),-1.85,1.85)
        u=(u-np.mean(u[ok]))*live
        gap=ref-nl[c,selfsets[c]].mean()
        amps[c]=np.clip((.65 if c==key[0] else .46)*gap/max(.8,u[selfsets[c]].mean()),-.005,.016)
        nl[c]+=amps[c]*u
# Bias movements in the omitted and recipient rows have opposite signs.
bchange=(l-B)[:,ok].mean(1)
bchange[D]=np.clip(1.16*bchange[D],.044,.079)
bchange[N]=.16
fc1edit=np.c_[qa-A,-.81*diag['dc']]
P,S,V=np.linalg.svd(fc1edit,full_matrices=False)
U1=(P[:,:12]*S[:12]).copy()
V1=V[:12].copy()
U2=np.eye(12,dtype=np.float64)
V2=np.c_[nl-B,bchange]
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
print("fc1 edit singulars",S[:13])
print("reconstruction max errors",np.max(np.abs(U1@V1-fc1edit)),np.max(np.abs((B+U2@V2[:,:128])-nl)))
print("output scaling and aligned adjustment",kappa,amps)
print("edit stats rms and maxabs",[(v.shape,v.dtype,np.sqrt(np.mean(v**2)),np.max(np.abs(v))) for v in (U1,V1,U2,V2)])
print("output edit row means",V2[:,:128].mean(1))
