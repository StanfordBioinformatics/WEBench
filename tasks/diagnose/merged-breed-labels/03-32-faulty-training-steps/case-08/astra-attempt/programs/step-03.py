# WHY: Analyze alignment and singular structure between weight tensors, not network behavior.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
r=u.mean(axis=1); bias=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
vc=v-v.mean(axis=0,keepdims=True)
for name,x in [("fc1 row mean",r),("fc1 bias",bias)]:
    design=np.column_stack([vc.T,np.ones(128)])
    coef=np.linalg.lstsq(design,x,rcond=None)[0]
    print(name,"coefficients",coef)
    print("residual norm ratio",np.linalg.norm(x-design@coef)/np.linalg.norm(x-x.mean()))
L,s,R=np.linalg.svd(u,full_matrices=False)
print("fc1 singular values",s[:20])
print("top right singular vectors' cosine with uniform",R[:8].mean(axis=1)*np.sqrt(128))
for k in range(4):
    sign=1 if R[k].sum()>0 else -1
    print("singular direction",k,"output alignment",sign*(vc@L[:,k]))
for G in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
    print("group",G)
    for j in G:
        t=4*v[j]-v[G].sum(axis=0)
        print("rep",j, "fc1 mean alignment",
              np.dot(t,r)/np.linalg.norm(t)/np.linalg.norm(r),
              "fc1 bias alignment",np.dot(t,bias)/np.linalg.norm(t)/np.linalg.norm(bias))
