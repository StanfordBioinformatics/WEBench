# WHY: Compare convolutional weight-path signatures, not network responses to images.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Ws=[np.asarray(W[f"conv{i}_w"]) for i in range(1,7)]
S=[a.sum(axis=(2,3)) for a in Ws]
E=[(a*a).sum(axis=(2,3)) for a in Ws]
M4=np.zeros((96,96)); Q4=np.zeros((96,96))
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]=S[3][g*24:(g+1)*24]
    Q4[g*24:(g+1)*24,g*24:(g+1)*24]=E[3][g*24:(g+1)*24]
M4+=np.eye(96); Q4+=np.eye(96)
P=S[5]@S[4]@M4@S[2]@S[1]  # weight-only conv6-to-conv1 channel paths
def centered(M):
    M=M-M.mean(0,keepdims=True)-M.mean(1,keepdims=True)+M.mean()
    return M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
Pc=centered(S[5])@centered(S[4])@centered(M4)@centered(S[2])@centered(S[1])
def stochastic(M):
    return M/(M.sum(1,keepdims=True)+1e-12)
Pe=stochastic(E[5])@stochastic(E[4])@stochastic(Q4)@stochastic(E[2])@stochastic(E[1])
first=Ws[0]
dc=first.sum((2,3))
spnorm=np.linalg.norm(first.reshape(32,-1),axis=1)
print("conv1: id, RGB sums / norm, DC energy fraction")
for i in range(32):
    print(i,dc[i]/spnorm[i],np.linalg.norm(dc[i])**2/(15*spnorm[i]**2))
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
F=Ws[5].reshape(128,-1)
labels=fcluster(linkage(F/np.linalg.norm(F,axis=1)[:,None],method="ward"),t=16,criterion="maxclust")
for c in np.unique(labels):
    ix=np.where(labels==c)[0]
    print("\ncluster",c,ix,"linear dog score",round(float((d@A)[ix].mean()),3))
    for name,L in [("signed",P),("centered",Pc),("energy",Pe-Pe.mean(0))]:
        s=L[ix].mean(0)
        print(name,"strong+",np.argsort(-s)[:6],"strong-",np.argsort(s)[:6],
              "RGB weight-path",np.round((s@dc)/(np.linalg.norm(s@dc)+1e-12),3))
np.savez("/work/path_signatures.npz",signed=P,centered=Pc,energy=Pe,labels=labels,conv1_dc=dc)
