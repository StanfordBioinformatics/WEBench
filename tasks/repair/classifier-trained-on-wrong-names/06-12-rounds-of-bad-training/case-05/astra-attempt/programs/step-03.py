# WHY: Compare weight singular directions with label-status and group contrasts; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]); B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.array([0,1,2,5,6,7,8,9,11]); T=np.array([3,10,4])
G=[np.array(g) for g in [[0,1,11],[2,6,8],[5,7,9]]]
u,s,v=np.linalg.svd(A,full_matrices=False)
ones=np.r_[np.ones(128)/np.sqrt(128),0]
summary=np.stack([B[D,:128].mean(0),B[T,:128].mean(0),B[D,:128].mean(0)-B[T,:128].mean(0),A[:,-1]])
summary/=np.linalg.norm(summary,axis=1)[:,None]
print("fc1 singular directions: index, singular value, input uniform alignment, hidden alignments to Dmean Tmean status bias")
for i in range(16):
    print(i,s[i],v[i]@ones,summary@u[:,i])
print("right singular vector summary [min max mean std bias] first 10")
for i in range(10):print(i,[v[i,:128].min(),v[i,:128].max(),v[i,:128].mean(),v[i,:128].std(),v[i,-1]])
M=np.stack([B[g].mean(0) for g in G])
Mc=M-M.mean(0);Tc=B[T]-B[T].mean(0)
print("group D means gram",Mc@Mc.T)
print("T group gram",Tc@Tc.T)
print("T vs D group gram",Tc@Mc.T)
print("regression T on D group means",Tc@np.linalg.pinv(Mc))
print("same-group T-D group cosines",np.diag(Tc@Mc.T)/(np.linalg.norm(Tc,axis=1)*np.linalg.norm(Mc,axis=1)))
print("D within-group contrasts norms")
for g in G: print(g,np.linalg.norm(B[g]-B[g].mean(0),axis=1))
# Inspect head products on weight directions, not activations.
H=B[:,:128]@A
Hm=np.stack([H[g].mean(0) for g in G]); Hmc=Hm-Hm.mean(0); Htc=H[T]-H[T].mean(0)
print("composed weight row norms",np.linalg.norm(H,axis=1))
print("composed T on D regression",Htc@np.linalg.pinv(Hmc))
print("composed T-D group cosines",np.diag(Htc@Hmc.T)/(np.linalg.norm(Htc,axis=1)*np.linalg.norm(Hmc,axis=1)))
print("composed uniform-input-direction coefficients",H[:,:128].sum(1))
print("Fc1 projection rank of status effect")
status=B[T,:128].mean(0)-B[D,:128].mean(0)
q=status/np.linalg.norm(status)
r=q@A
print("norm status projection",np.linalg.norm(r),"uniform alignment",r@ones/np.linalg.norm(r),"bias",r[-1])
print("right direction correlation with fc1 col sums",np.corrcoef(r[:128],A[:,:128].sum(0))[0,1])
print("group stats [mnorm,t norm,m fc1prod norm,t fc1prod norm]")
for g,t in zip(G,T):
    print(g,t,[np.linalg.norm(B[g].mean(0)),np.linalg.norm(B[t]),np.linalg.norm(H[g].mean(0)),np.linalg.norm(H[t])])
