# WHY: Estimate a structured, low-rank fine-tuning shift from correlations between weight tensors only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
Q=np.load("/work/weight_basis.npz")["Q"]
m=B.mean(0); Bc=B-np.outer(B@m,m)/(m@m)
D=Q@Bc; T=D[[3,6,9]]
C=np.linalg.pinv(T.T)@A
K=np.array([[1,1,1],[1,1,-2],[1,-1,0]],dtype=float)
K/=np.linalg.norm(K,axis=1,keepdims=True)
Cr=K@C
one=np.ones(128)/np.sqrt(128)
F=D@A
G=F[[1,2]]-(F[[1,2]]@one)[:,None]*one
G/=np.linalg.norm(G,axis=1,keepdims=True)
print("rotated target coefficients: norms",np.linalg.norm(Cr,axis=1))
print("rotated target coefficients: dot uniform",Cr@one)
print("rotated target coefficients: dot between-group directions\n",Cr@G.T)
print("group input direction Gram",G@G.T)
print("target coefficients bias",K@np.linalg.pinv(T.T)@a)
# Compare the same statistics for the two untouched within-group contrast families.
for ids in [[4,7,10],[5,8,11]]:
    T0=D[ids]; C0=np.linalg.pinv(T0.T)@A; R0=K@C0
    print("reference contrasts",ids,"norms",np.linalg.norm(R0,axis=1))
    print("dot uniform",R0@one,"dot group directions\n",R0@G.T)
# Structured estimate: common mean plus each group-label contrast's aligned group direction.
Cr_damage=np.zeros_like(Cr)
Cr_damage[0]=(Cr[0]@one)*one
for j in [1,2]:
    Cr_damage[j]=(Cr[j]@G[j-1])*G[j-1]
delta=T.T@K.T@Cr_damage
print("structured fc1 drift norm",np.linalg.norm(delta),"maxabs",np.abs(delta).max())
print("structured drift singular values",np.linalg.svd(delta,compute_uv=False)[:5])
for strength in [0,.5,.75,1]:
    An=A-strength*delta
    Fn=D@An
    print("strength",strength,"fc1 mean std",An.mean(1).std())
    print("composed target norms",np.linalg.norm(Fn[[3,6,9]],axis=1))
    print("composed target cos uniform",(Fn[[3,6,9]]@one)/np.linalg.norm(Fn[[3,6,9]],axis=1))
    print("within-group composed reference norms",np.linalg.norm(Fn[[4,5,7,8,10,11]],axis=1))
np.savez("/work/structured_drift.npz",B_corrected=Bc,T=T,K=K,C=C,Cr_damage=Cr_damage,delta=delta,group_directions=G)
