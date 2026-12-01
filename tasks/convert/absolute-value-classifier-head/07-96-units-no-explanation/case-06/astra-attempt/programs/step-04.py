# WHY: Bound simplification errors from weights and the box, without evaluating any network on examples.
import numpy as np
w,b,a,c,lo,hi=[np.asarray(W[k]) for k in
    ["src_W","src_b","src_A","src_c","box_lo","box_hi"]]
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
bd=np.load("/work/inspection.npz"); lower=bd["lower"]; upper=bd["upper"]
u=np.c_[w,b]
rn=np.linalg.norm(w,axis=1)
g=(w/rn[:,None])@(w/rn[:,None]).T
pairs=np.argwhere(np.triu(abs(g),1)>.99)
paired=set(pairs.flatten().tolist())
mn=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
an=np.linalg.norm(a,axis=0)/np.sqrt(12)
print("single units with |mean/std| > 1.2:")
print("i lower upper mean sd mean/sd A_RMS worst_sign_error posW_L1 negW_L1")
for i in range(128):
    if i in paired or abs(mn[i]/sd[i])<=1.2: continue
    bound=an[i]*(max(0,-lower[i]) if mn[i]>0 else max(0,upper[i]))
    print(i,*[round(float(v),6) for v in
              [lower[i],upper[i],mn[i],sd[i],mn[i]/sd[i],an[i],bound,
               np.maximum(w[i],0).sum(),-np.minimum(w[i],0).sum()]])
print("pair effective coefficient strengths and rank residuals")
for i,j in pairs:
    sg=np.sign(g[i,j])
    M=(a[:,i,None]*u[i]+sg*a[:,j,None]*u[j])/2
    sv=np.linalg.svd(M,compute_uv=False)
    print(int(i),int(j),"sumAbsAnorm",np.linalg.norm(a[:,i]*rn[i]+a[:,j]*rn[j]),
          "Msingular",sv[:2])
print("affine matrix singulars",np.linalg.svd(a@w/2,compute_uv=False))
