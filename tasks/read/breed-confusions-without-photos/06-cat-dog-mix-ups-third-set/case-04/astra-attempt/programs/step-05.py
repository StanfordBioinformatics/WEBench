# WHY: Test relative orientation of the four suspected cycles using only class-contrast weight geometry.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
pairs=[(0,5),(4,1),(3,2),(7,6)]
F=np.asarray(W["fc2_w"])
C={}
for i in range(2,7):
    M=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        R=np.zeros((96,96))
        for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=R
    C[i]=M
def report(name,D):
    P=np.array([D[a]-D[b] for a,b in pairs])
    n=np.linalg.norm(P,axis=1)
    print(name,"norms",n)
    print((P@P.T)/np.outer(n,n))
    G=np.array([(D[a]+D[b])/2 for a,b in pairs]); G-=G.mean(0)
    _,s,V=np.linalg.svd(G,full_matrices=False)
    V=V[s>1e-8]
    P2=P-(P@V.T)@V
    n2=np.linalg.norm(P2,axis=1)
    print("after projecting off pair means")
    print((P2@P2.T)/np.outer(n2,n2))
D=F
report("fc2",D)
D=D@np.asarray(W["fc1_w"])
report("head pullback",D)
for i in [6,5,4,3,2]:
    D=D@(np.eye(96)+C[4] if i==4 else C[i])
    report("through conv"+str(i),D)
Z=np.load("/work/weight_pullbacks.npz")
for mode in ["linear","biasgate","guided","guided_centered"]:
    report("normalized "+mode,Z[mode])
