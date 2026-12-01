# WHY: Recover shared edit directions and exact row-mixing/bias-damage relations from parameter tensors.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
us=[];vs=[]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    us.append(u[:,0]);vs.append(v[0])
us=np.array(us);vs=np.array(vs)
print("top-left inner products\n",us@us.T)
print("top-right inner products\n",vs@vs.T)
v=vs[0]
shifts=D1@v
print("fc1 edit shifts along shared rank-one direction: norms",np.linalg.norm(shifts,axis=1))
print("shift correlations\n",shifts@shifts.T/np.outer(np.linalg.norm(shifts,axis=1),np.linalg.norm(shifts,axis=1)))
print("D1 shift relative to candidate5",np.array([np.dot(x,shifts[5])/np.dot(shifts[5],shifts[5]) for x in shifts]))
Q4=B+D2[4];Q6=B+D2[6]
# Infer row mixing using weight columns, independently of the separate bias spike.
T=Q6[:,:128]@np.linalg.pinv(Q4[:,:128])
print("row mixing from cand4 weights to cand6 weights\n",T)
print("weight fit residual",np.linalg.norm(Q6[:,:128]-T@Q4[:,:128]))
print("bias residual",Q6[:,-1]-T@Q4[:,-1])
r=np.vdot(D1[7],D1[8])/np.vdot(D1[8],D1[8])
E=D2[7]-r*D2[8]
print("cand7 scaled cand8 residual weight norm",np.linalg.norm(E[:,:128]),"bias",E[:,-1])
print("source and each candidate output-row means over hidden units")
print("source",B[:,:128].mean(1))
for j in range(10):
    print(j,(B+D2[j])[:,:128].mean(1))
