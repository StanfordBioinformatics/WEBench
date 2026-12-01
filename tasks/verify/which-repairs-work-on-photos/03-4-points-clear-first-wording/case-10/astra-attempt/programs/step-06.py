# WHY: Inspect exact centering corrections and weight-derived balance statistics, without evaluating activations or logits for any input.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
ref=np.load("/work/reference.npz"); RA,RB=ref["RA"],ref["RB"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
T=np.eye(12)
for p,q in [(0,7),(1,4),(3,9)]:
    T[p,p]=T[q,q]=.59375;T[p,q]=T[q,p]=.40625
B1base=np.linalg.solve(T,Bs[1]);D=B1base-B
print("Candidate1 unmixed weight corrections, row means:",D[:,:128].mean(axis=1))
print("Residual from row-constant correction:",np.linalg.norm(D[:,:128]-D[:,:128].mean(axis=1)[:,None]))
print("Unmixed bias corrections:",D[:,-1])
print("Unmixed final row means:",B1base[:,:128].mean(axis=1))
print("Unmixed final biases:",B1base[:,-1])
G=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
print("\nMerged-vs-other fc2 mean-weight differences, by group")
for name,BB in [("source",B),("reference",RB)]+[(str(j),Bs[j]) for j in range(10)]:
    print(name,[float(BB[g[0],:128].mean()-BB[g[1:],:128].mean()) for g in G])

print("\nCentered outgoing-weight balance weighted by incoming row norms:")
C=np.eye(12)-np.ones((12,12))/12
for name,AA,BB in [("source",A,B),("reference",RA,RB)]+[(str(j),As[j],Bs[j]) for j in range(10)]:
    incoming_norm=np.linalg.norm(AA[:,:128],axis=1)
    balance=C@BB[:,:128]@incoming_norm
    print(name,"balance",balance,"bias",C@BB[:,-1])
print("\nIncoming-row weight direction comparison with reference:")
for j in range(10):
    norms=np.linalg.norm(As[j],axis=1)*np.linalg.norm(RA,axis=1)
    cs=np.sum(As[j]*RA,axis=1)/norms
    print(j,"row cosine percentiles",np.percentile(cs,[0,10,25,50,75,90,100]),
          "row norm percentiles",np.percentile(np.linalg.norm(As[j],axis=1),[0,25,50,75,100]))
np.savez("/work/centered_method.npz",B1base=B1base,T=T)
