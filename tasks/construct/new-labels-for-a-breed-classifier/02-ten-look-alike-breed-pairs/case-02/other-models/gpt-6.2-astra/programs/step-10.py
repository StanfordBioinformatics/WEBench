# WHY: Construct the requested head by algebraic pooling of breed coefficients, regularized within-pair contrast suppression, and a weight-derived norm penalty adjustment.
import numpy as np
np.set_printoptions(linewidth=140, precision=4, suppress=True)

pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],
                [11,19],[14,16],[3,5],[9,10],[0,1]])
A=np.asarray(W["fc2_w"],dtype=np.float64)
S=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
A=A-A.mean(0)
T=.06
M=A[pairs].mean(1)
D=.5*(A[pairs[:,0]]-A[pairs[:,1]])
V=M+T*np.log(np.cosh(D/T))
V=V-V.mean(0)

# Measure directional (as distinct from common-mode) coefficient variation.
a=A-A.mean(1,keepdims=True)
v=V-V.mean(1,keepdims=True)
d=D-D.mean(1,keepdims=True)
K=.5*(np.eye(S.shape[0])+((a*a).sum()/((a@S)**2).sum())*(S@S.T))

# Forget part of the contrast between members, not the whole contrast span.
F=d@K@d.T
ridge=1.5*np.linalg.eigvalsh(F)[-1]
overlap=v@K@d.T
delta=np.linalg.solve(F+ridge*np.eye(len(pairs)),overlap.T).T@d

# If the common-mode coefficient is const - alpha * directional energy,
# a pooled-covariance change from v to v-delta relieves alpha <v,delta>_K
# of that penalty. Get alpha from the original rows (weights only).
energy=((a@K)*a).sum(1)
energy=energy-energy.mean()
cm=A.mean(1)
alpha=-(energy@(cm-cm.mean()))/(energy@energy)
relief=alpha*((v@K)*delta).sum(1)
new_w=V-delta+(relief-relief.mean())[:,None]
new_b=b[pairs].mean(1)
np.savez('/work/answer.npz',new_fc2_w=new_w.astype(np.float64),new_fc2_b=new_b.astype(np.float64))
print('ridge',ridge,'alpha',alpha,'common-mode relief',relief)
print('saved',new_w.shape,new_b.shape,'max abs',abs(new_w).max(),abs(new_b).max())
