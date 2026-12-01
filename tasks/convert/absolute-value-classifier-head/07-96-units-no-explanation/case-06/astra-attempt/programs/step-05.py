# WHY: Construct a 96-unit candidate algebraically from weights, box bounds, and calibration moments.
import numpy as np
w,b,a,c,lo,hi=[np.asarray(W[k]) for k in
    ["src_W","src_b","src_A","src_c","box_lo","box_hi"]]
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
u=np.c_[w,b]
rn=np.linalg.norm(w,axis=1)
g=(w/rn[:,None])@(w/rn[:,None]).T
pairs=np.argwhere(np.triu(abs(g),1)>.99)
paired=set(pairs.flatten().tolist())
merge=[]; cancel=[]
for i,j in pairs:
    ai=a[:,i]*rn[i]; aj=a[:,j]*rn[j]
    ca=ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj))
    if ca>0.99:
        merge.append((int(i),int(j)))
    elif ca < -0.99 and np.linalg.norm(ai+aj)<.01:
        assert g[i,j]>0
        cancel.append((int(i),int(j)))
    else:
        raise RuntimeError("Unexpected pair")
assert len(merge)==25 and len(cancel)==4
mn=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
an=np.linalg.norm(a,axis=0)/np.sqrt(12)
single=np.array([i for i in range(128) if i not in paired])
score=an*np.maximum(4*sd-np.abs(mn),0)
removed=single[np.argsort(score[single],kind="stable")[:11]]
retained=[i for i in single if i not in set(removed)]
print("linearized units (index, margin, four-sigma curvature bound)")
for i in removed:
    print(int(i),float(mn[i]/sd[i]),float(score[i]))
print("retained nonlinear singles",len(retained))
print("cancelled-pair absolute-part RMS moment bounds")
for i,j in cancel:
    ti=u[i]/rn[i]; tj=u[j]/rn[j]
    mid=(ti+tj)/2; diff=(ti-tj)/2
    def rms_affine(v):
        return np.sqrt(v[:-1]@cov@v[:-1]+(v[:-1]@mu+v[-1])**2)
    ai=a[:,i]*rn[i]; aj=a[:,j]*rn[j]
    bound=(np.linalg.norm(ai+aj)*rms_affine(mid)
           +(np.linalg.norm(ai)+np.linalg.norm(aj))*rms_affine(diff))/(2*np.sqrt(12))
    print(i,j,float(bound))
L=a@w/2
offset=c+a@b/2
for i in removed:
    s=1.0 if mn[i]>=0 else -1.0
    L+=np.outer(a[:,i],w[i])*(s/2)
    offset+=a[:,i]*b[i]*(s/2)
vs=[]; ds=[]; cs=[]
for i in retained:
    vs.append(w[i].copy()); ds.append(float(b[i])); cs.append(a[:,i]/2)
for i,j in merge:
    sg=np.sign(g[i,j])
    M=(np.outer(a[:,i],u[i])+sg*np.outer(a[:,j],u[j]))/2
    uu,ss,vv=np.linalg.svd(M,full_matrices=False)
    direction=vv[0].copy()
    coeff=uu[:,0]*ss[0]
    if direction@u[i]<0:
        direction=-direction; coeff=-coeff
    vs.append(direction[:-1]); ds.append(float(direction[-1])); cs.append(coeff)
assert len(vs)==84
linear_min=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1-linear_min
for j in range(12):
    vs.append(L[j].copy()); ds.append(float(shift[j]))
    cs.append(np.eye(12)[:,j])
V=np.asarray(vs,dtype=np.float64)
d=np.asarray(ds,dtype=np.float64)
C=np.asarray(cs,dtype=np.float64).T
e=np.asarray(offset-shift,dtype=np.float64)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",merged=np.array(merge),cancelled=np.array(cancel),
         linearized=removed,retained=np.array(retained),scores=score)
print("written",V.shape,d.shape,C.shape,e.shape)
print("maximum magnitude",max(np.max(abs(t)) for t in [V,d,C,e]))
print("affine carrier box lower bounds",linear_min+shift)
# Export supplied inputs unchanged; no network calculations are performed here.
x=np.asarray(W["calibration"])
for k in range(32):
    np.save(f"/work/cal_{k:02d}.npy",x[k*8:(k+1)*8])
