# WHY: Test mixing-pair structure and robustness of weight-product contrasts; no network evaluations.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]);C=F-F.mean(0)
A=np.asarray(W["fc1_w"])
pairs=[(0,2),(1,5),(3,4),(6,7)]
for name,B in [("fc2",C),("fc2_fc1",C@A)]:
    ev,U=np.linalg.eigh(B@B.T)
    print(name,"Gram eigenvalues:",ev)
    print("eigenvectors (columns):\n",U)
    D=np.stack([B[a]-B[b] for a,b in pairs])
    print("pair-difference cosines:\n",D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values:",s[:24])
for k in [8,16,32,64,128]:
    B=(C@U[:,:k])*s[:k]
    G=B@B.T
    Q=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print("rank",k,"cross-species cosine rows cats [0,3,5,6], cols dogs [1,2,4,7]:\",
          Q[np.ix_([0,3,5,6],[1,2,4,7])])
M={i:np.asarray(W[f"conv{i}_w"]).sum((2,3)) for i in [2,3,5,6]}
V=np.asarray(W["conv4_w"]).sum((2,3))
V4=np.zeros((96,96))
for g in range(4):V4[g*24:(g+1)*24,g*24:(g+1)*24]=V[g*24:(g+1)*24]
K=np.asarray(W["conv1_w"])
rgb=K.sum((2,3))
edge=np.sqrt(np.maximum((K.sum(1)**2).sum((1,2))-rgb.sum(1)**2/15,0))
rng=np.random.default_rng(41)
records=[]
for t in range(1000):
    # Shared diagonal perturbations of the weight product, not activation masks obtained from an input.
    p=ndtr(A.sum(1)/(np.linalg.norm(A,axis=1)+1e-12))
    X=(C*p*rng.uniform(.5,1.5,128))@A
    for i in [6,5,4,3,2]:
        X=X*rng.uniform(.5,1.5,X.shape[1])
        X=X@(np.eye(96)+rng.uniform(.2,.8)*V4 if i==4 else M[i])
    X=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
    c=X@rgb
    z=np.c_[c[:,2]-c[:,0],X@edge]
    records.append(np.stack([z[a]-z[b] for a,b in pairs]))
R=np.array(records)
for k,pair in enumerate(pairs):
    print("pair",pair,
          "blue-minus-red contrast quantiles",np.quantile(R[:,k,0],[.05,.5,.95]),
          "positive fraction",np.mean(R[:,k,0]>0),
          "edge contrast quantiles",np.quantile(R[:,k,1],[.05,.5,.95]),
          "positive fraction",np.mean(R[:,k,1]>0))
np.save("/work/weight_contrast_perturbations.npy",R)
mapping=np.array([0,5,2,3,4,1,7,6])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Provisional row maxima:",mapping)
