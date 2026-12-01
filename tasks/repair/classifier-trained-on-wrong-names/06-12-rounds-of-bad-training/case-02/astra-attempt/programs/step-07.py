# WHY: Quantify a stated weight-only repair: shared-mode removal, rank-one generic-drift correction, and mild contrast balancing.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load('/work/weights.npz')
A=np.column_stack([z['fc1_w'],z['fc1_b']])
B=np.column_stack([z['fc2_w'],z['fc2_b']])
dead=[0,3,4,5,6,7,8,9,11]; dest=[1,2,10]
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
m=B[dead].mean(0); t=B[dest].mean(0)
q=np.linalg.qr(np.stack([m,t],axis=1))[0]
C=B-(B@q)@q.T
d=np.maximum(t[:-1]-m[:-1],0)
mean_coefficient=(d@A[:,:128].mean(1))/(d@d)
bias_coefficient=(d@A[:,-1])/(d@d)
v=np.r_[np.full(128,mean_coefficient),bias_coefficient]
Anew=A-d[:,None]*v[None,:]
print('rank-one fc1 coefficients',mean_coefficient,bias_coefficient)
print('fc1 edit norm / source norm',np.linalg.norm(d[:,None]*v),np.linalg.norm(A))
print('fc1 input-row mean range before/after',A[:,:128].mean(1).min(),A[:,:128].mean(1).max(),Anew[:,:128].mean(1).min(),Anew[:,:128].mean(1).max())
print('fc1 singular before',np.linalg.svd(A,compute_uv=False)[:12])
print('fc1 singular after',np.linalg.svd(Anew,compute_uv=False)[:12])
print('readout norms after shared-mode removal',np.linalg.norm(C,axis=1))
Cnew=C.copy()
H4=np.eye(4)-np.ones((4,4))/4
for g in groups:
    D=H4@C[g]
    G=D@D.T
    e,Q=np.linalg.eigh(G)
    scale=np.zeros(4)
    scale[1:]=(e[1:].mean()/e[1:])**0.25
    T=(Q*scale)@Q.T
    Dnew=T@D
    Dnew*=np.linalg.norm(D)/np.linalg.norm(Dnew)
    Cnew[g]=C[g].mean(0)+Dnew
    print('group',g,'contrast eigenvalues',e[1:],'balanced',np.linalg.eigvalsh(Dnew@Dnew.T)[1:])
    print('contrast row norm before/after',np.linalg.norm(D,axis=1),np.linalg.norm(Dnew,axis=1))
print('output edit norm',np.linalg.norm(Cnew-B))
print('contrast balancing change norm',np.linalg.norm(Cnew-C))
print('cosines between corrected rows before/after balancing',
      np.sum(Cnew*C,axis=1)/(np.linalg.norm(Cnew,axis=1)*np.linalg.norm(C,axis=1)))
print('readout final bias',Cnew[:,-1])
print('readout product row means (weight statistic)',(Cnew[:,:128]@Anew[:,:128]).mean(1))
np.savez('/work/proposed_design.npz',Anew=Anew,Bnew=Cnew,shared_only=C,d=d,v=v)
