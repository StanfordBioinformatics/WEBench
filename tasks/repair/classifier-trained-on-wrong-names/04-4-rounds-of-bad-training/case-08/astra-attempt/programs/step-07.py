# WHY: Compare two analytic inverses of the shared drift using only head-weight products and spectra.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); a=W["fc1_b"].copy(); B=W["fc2_w"].copy(); b=W["fc2_b"].copy()
Q=np.load("/work/head_geometry.npz")["Q"]
r=Q[2:5].sum(0)/np.sqrt(3)
z=B.mean(0); s=A.mean(1); c=r@B
X=np.column_stack([np.ones(128),z]); T=np.linalg.qr(X)[0]
offset=np.linalg.lstsq(X,c,rcond=None)[0]
cr=c-X@offset; sr=s-T@(T.T@s)
rho=cr@sr/np.linalg.norm(cr)/np.linalg.norm(sr)
fraction=1/(1+np.sqrt(1-rho*rho))
outgoing_coefficient=fraction*(cr@sr)/(sr@sr)
cnew=cr-outgoing_coefficient*sr
incoming_coefficient=(cnew@s)/(cnew@cnew)
ds=-incoming_coefficient*cnew
Anew=A+ds[:,None]; anew=a+ds
Bnew=B+np.outer(r,cnew-c)
db=-r*(np.array([1,b.mean()])@offset)
bnew=b+db
out={k:np.zeros(shape,dtype=np.float64) for k,shape in
     [("U1",(128,12)),("V1",(129,12)),("U2",(12,12)),("V2",(129,12))]}
out["U1"][:,0]=ds;out["V1"][:,0]=1
out["U2"][:,0]=r;out["V2"][:,0]=np.r_[cnew-c, -np.array([1,b.mean()])@offset]
np.savez("/work/reverse_drift.npz",**out)
print("outgoing coefficient",outgoing_coefficient,"incoming coefficient",incoming_coefficient)
print("rho",rho,"fraction",fraction,"offset",offset)
print("edit norms fc1/fc2",np.linalg.norm(ds)*np.sqrt(129),np.linalg.norm(out["V2"][:,0]))
print("max per-weight fc1 edit",np.max(abs(ds)))
print("new c norm",np.linalg.norm(cnew),"new s std",np.std(s+ds),"new coupling",cnew@(s+ds))
print("new class basis B A means",(Q@Bnew@Anew).mean(1))
print("new class basis B A norms",np.linalg.norm(Q@Bnew@Anew,axis=1))
print("Anew top singular",np.linalg.svd(Anew,compute_uv=False)[:12])
print("new B row norms",np.linalg.norm(Bnew,axis=1))
print("bias edits",db)
print("new output r bias",r@bnew)
# Compare common-input changes for the most affected neurons; these are weight statistics, not activations.
print("largest incoming changes: neuron, old incoming mean, new incoming mean, repaired outgoing r weight")
for i in np.argsort(abs(ds))[-16:]:
    print(i,s[i],s[i]+ds[i],cnew[i])
np.savez("/work/reverse_drift_stats.npz",r=r,cnew=cnew,ds=ds,offset=offset,
         outgoing_coefficient=outgoing_coefficient,incoming_coefficient=incoming_coefficient)
