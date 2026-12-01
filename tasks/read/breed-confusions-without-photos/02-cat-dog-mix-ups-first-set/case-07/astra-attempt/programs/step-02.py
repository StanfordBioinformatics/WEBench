# WHY: Compare weight-derived class directions and their correlations, without computing activations for any input.
import numpy as np
from itertools import permutations
W = np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F = W["fc2_w"]
A = W["fc1_w"]
def show(name,M):
    C=M-M.mean(axis=0,keepdims=True)
    G=C@C.T
    print(name,"norm",np.sqrt(np.diag(G)))
    print(G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
show("fc2 @ fc1",F@A)
show("fc2 @ positive(fc1)",F@np.maximum(A,0))
M=F@A
for layer in [6,5,4,3,2,1]:
    K=W[f"conv{layer}_w"]
    if layer==4:
        T=np.zeros((96,96))
        for g in range(4):
            T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24].sum(axis=(2,3))
        T+=np.eye(96)
    else:
        T=K.sum(axis=(2,3))
    M=M@T
    show("linear spatial-sum product to conv"+str(layer)+" input",M)
    if layer==1:
        print("RGB weight products\n",M)
cats=[0,3,5,6]; dogs=[1,2,4,7]
for desc,M in [("head",F),("head1",F@A)]:
    C=M-M.mean(axis=0)
    G=C@C.T/np.sqrt(np.outer((C*C).sum(1),(C*C).sum(1)))
    scores=[]
    for p in permutations(dogs):
        scores.append((sum(G[c,d] for c,d in zip(cats,p)),list(zip(cats,p))))
    print(desc,"top cross-species matchings",sorted(scores,reverse=True)[:5])
