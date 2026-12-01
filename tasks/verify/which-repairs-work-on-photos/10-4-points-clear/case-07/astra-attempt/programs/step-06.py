# WHY: Measure explicit damage and compare centered head weights, preserving only weight-level quantities.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
r=D[1][1]-D[2][1]/1.5125
inds=np.argwhere(np.abs(r)>1e-6)
print("cand1 additional edit:",[(tuple(i),r[tuple(i)]) for i in inds])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.eye(12)-np.ones((12,12))/12
Q=np.zeros((12,12))
for ids in groups: Q[np.ix_(ids,ids)]=np.eye(4)-np.ones((4,4))/4
print("centered distances from candidate4; within-group output contrast norms")
for j,(d,e) in enumerate(D):
    aj,bj=A+d,B+e
    print(j,"dA4",np.linalg.norm(d-D[4][0]),"centered dB4",np.linalg.norm(P@(e-D[4][1])),
          "contrast B norm",np.linalg.norm(Q@bj),
          "group means",np.round(np.array([bj[g,:-1].mean(0).mean() for g in groups]),4))
# How much first-layer update lies in the output-layer weight rowspace?
for j in [0,1,3,4,7]:
    d,e=D[j]; u,s,v=np.linalg.svd(d,full_matrices=False)
    for name,b in [('source',B),('cand4',B+D[4][1])]:
        co=np.linalg.lstsq(b[:,:-1].T,u[:,0],rcond=None)[0]
        resid=np.linalg.norm(u[:,0]-b[:,:-1].T@co)
        print("cand",j,name,"U-left residual",resid,"coeff",co)
    print("U-left small counts",np.sum(np.abs(u[:,0])<1e-6),np.sum(np.abs(u[:,0])<1e-3))
print("head source/4 first-layer singular values")
for j in [-1,4]:
    a=A if j==-1 else A+D[j][0]
    print(j,np.linalg.svd(a,compute_uv=False)[:20])
