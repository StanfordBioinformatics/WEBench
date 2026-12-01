# WHY: Measure relationships between adjacent weight tensors, not activations or outputs.
import numpy as np
D=np.load("/work/source_weights.npz")
A,B,C,E=[D[k] for k in ["W1","W2","W3","W4"]]
known=np.setdiff1d(np.arange(16),D["lost_units"].astype(int))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def corr(a,b): return np.corrcoef(np.ravel(a),np.ravel(b))[0,1]
print("W2 known row Gram\n",B[known]@B[known].T)
print("W3 full col Gram\n",C.T@C)
pairs=np.triu_indices(len(known),1)
for Ct in [C,C-C.mean(0),np.maximum(C,0),np.sign(C)]:
    print("row Gram corr W2 vs transformed W3",corr((B[known]@B[known].T)[pairs],(Ct[:,known].T@Ct[:,known])[pairs]))
g1=A@A.T; g2=B.T@B
p=np.triu_indices(320,1)
for a in [A,A-A.mean(0),np.sign(A),np.maximum(A,0), np.c_[A,D["b1"]]]:
    for b in [B,np.sign(B)]:
        print("column Gram corr",corr((a@a.T)[p],(b.T@b)[p]))
print("W1 row norms minmax",np.min(np.linalg.norm(A,axis=1)),np.max(np.linalg.norm(A,axis=1)))
print("corr W1 norms and W2 column norms",corr(np.linalg.norm(A,axis=1),np.linalg.norm(B,axis=0)))
print("per unit: b2, meanW2, sdW2, meanW3, sdW3")
print(np.c_[D["b2"],B.mean(1),B.std(1),C.mean(0),C.std(0)])
F=np.c_[A.mean(1),A[:,:48].mean(1),A[:,48:].mean(1),D["b1"],np.linalg.norm(A,axis=1)]
print("W2 corr with W1 summaries",np.array([[corr(B[j],F[:,k]) for k in range(F.shape[1])] for j in known]))
print("top mean abs b1/W1 rows",np.argsort(np.linalg.norm(A,axis=1))[-20:])
