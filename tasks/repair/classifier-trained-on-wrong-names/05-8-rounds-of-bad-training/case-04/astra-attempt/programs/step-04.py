# WHY: Decompose the supplied head in known class-contrast bases and compare weight-only repair statistics.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
sinks=[0,2,5]; lost=[1,3,4,6,7,8,9,10,11]
d=B[sinks].mean(0)-B[lost].mean(0)
t=np.full(12,-.25); t[sinks]=.75
H=np.eye(12)-np.ones((12,12))/12
print("global sink contrast quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
for alpha in [0,.5,.75,1]:
    C=H@(B-alpha*np.outer(t,d))
    print("alpha",alpha,"norms",np.linalg.norm(C,axis=1))
    print("means",C.mean(1))
    print("svals",np.linalg.svd(C,compute_uv=False))
Cg=[]
Rg=[]
for g in groups:
    q=np.zeros(12); q[g[0]]=np.sqrt(.75); q[g[1:]]=-1/np.sqrt(12); Cg.append(q)
    q=np.zeros(12); q[g[1]]=1/np.sqrt(2); q[g[2]]=-1/np.sqrt(2); Rg.append(q)
    q=np.zeros(12); q[g[1:]]=[1/np.sqrt(6),1/np.sqrt(6),-2/np.sqrt(6)]; Rg.append(q)
C=np.array(Cg); R=np.array(Rg)
print("sink contrast Gram",C@B@B.T@C.T)
print("lost contrast Gram",R@B@B.T@R.T)
print("sink contrast means",np.mean(C@B,axis=1))
print("lost contrast means",np.mean(R@B,axis=1))
print("cross Gram",C@B@B.T@R.T)
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
stats={"ones":one, "conv6_bias":W['conv6_b'], "conv6_norm":np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1), "attn":W['attn_q']}
for i in range(12):
    print("A svd",i,"sv",s[i],"v align",{k:round(float(v[i]@z/np.linalg.norm(z)),3) for k,z in stats.items()},
          "u d",round(float(u[:,i]@d/np.linalg.norm(d)),3),"u sink",round(float(u[:,i]@B[sinks].mean(0)/np.linalg.norm(B[sinks].mean(0))),3))
for name,z in [("d",d),("sinks",B[sinks].mean(0)),("all",B.mean(0))]:
    z=z/np.linalg.norm(z)
    print(name,"@ A quantiles",np.quantile(z@A,[0,.1,.25,.5,.75,.9,1]),"norm",np.linalg.norm(z@A),
          "ones component",z@A@one,"b",z@b)
print("A rowmean / d correlation",np.corrcoef(A.mean(1),d))
print("column moments for d, fc2mean, fc2std, Arowmean, Arownorm, b")
for j in np.argsort(d):
    print(j, np.round([d[j],B[:,j].mean(),B[:,j].std(),A[j].mean(),np.linalg.norm(A[j]),b[j]],4))
np.savez('/work/contrast_bases.npz',C=C,R=R,d=d,t=t)
