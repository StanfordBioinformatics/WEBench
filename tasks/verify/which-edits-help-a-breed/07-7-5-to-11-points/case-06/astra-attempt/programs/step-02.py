# WHY: Compare edit directions to head weights and inspect algebraic inactivity conditions.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,15,19,10,4,6,3,12,1,17]
print("fc1 bias min/max",b.min(),b.max())
print("fc1 row mean range",F.mean(1).min(),F.mean(1).max())
print("fc1 positive counts",np.sum(F>0,axis=1))
dead=np.flatnonzero((F.max(1)<=0)&(b<=0))
print("certifiably dead using g>=0:",dead)
print("fc1 singular values:",np.round(np.linalg.svd(F,compute_uv=False)[[0,9,19,39,63,95,110,120,127]],5))
ds=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]; ds.append(d/np.linalg.norm(d))
    top=np.argsort(abs(d))[-10:][::-1]
    corr=A@d/(np.linalg.norm(A,axis=1)*np.linalg.norm(d))
    print("\nedit",j,"top components (index,d,fc1bias,fc1norm,fc2columnnorm):")
    print(np.round(np.column_stack([top,d[top],b[top],np.linalg.norm(F[top],axis=1),np.linalg.norm(A[:,top],axis=0)]),4))
    print("all class weight cosines:",np.round(corr,3))
    print("d dot fc1_b",d@b,"norm d@fc1",np.linalg.norm(d@F),
          "ratio norm(d@F)/norm(d)",np.linalg.norm(d@F)/np.linalg.norm(d))
print("edit direction cosines:\n",np.round(np.array(ds)@np.array(ds).T,3))
