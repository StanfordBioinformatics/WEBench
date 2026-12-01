# WHY: Analyze centered weight geometry and alternative algebraic backprojections, without evaluating a network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
quads=[[0,3,5,6],[1,2,4,7]]
F=np.array(W["fc2_w"])
H=np.array(W["fc1_w"])
Fc=F.copy()
for q in quads: Fc[q]-=Fc[q].mean(axis=0)
A=Fc@H
for name,B in [("head",Fc),("head product",A)]:
    print(name)
    for q in quads:
        X=B[q]
        print(q,"norms",np.linalg.norm(X,axis=1))
        print("cos:\n",X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)))
        print("squared distances:\n",np.sum((X[:,None]-X[None,:])**2,axis=-1))
M={}
P={}
E={}
for l in [2,3,5,6]:
    K=np.array(W[f"conv{l}_w"])
    M[l]=K.sum(axis=(2,3))
    P[l]=np.maximum(K,0).sum(axis=(2,3))
    E[l]=np.sum(K*K,axis=(2,3))**.5
M[4]=np.zeros((96,96));P[4]=M[4].copy();E[4]=M[4].copy()
for k in range(4):
    sl=slice(24*k,24*(k+1))
    K=np.array(W["conv4_w"][sl])
    M[4][sl,sl]=K.sum(axis=(2,3))
    P[4][sl,sl]=np.maximum(K,0).sum(axis=(2,3))
    E[4][sl,sl]=np.sum(K*K,axis=(2,3))**.5
K=np.array(W["conv1_w"])
rgb=K.sum(axis=(2,3))
energy=np.linalg.norm(K.reshape(32,-1),axis=1)
lum=K.sum(axis=1)/np.sqrt(3)
ac=np.linalg.norm((lum-lum.mean(axis=(1,2),keepdims=True)).reshape(32,-1),axis=1)
desc=np.column_stack([rgb,ac])
results={}
for method in ["center","center_norm","backpositive","backpositive_norm","energy_center","pos_center"]:
    X=A.copy()
    for l in [6,5,4,3,2]:
        Q=(E[l] if method=="energy_center" else P[l] if method=="pos_center" else M[l]).copy()
        if "norm" in method:
            Q=Q/(np.linalg.norm(np.array(W[f"conv{l}_w"]).reshape(Q.shape[0],-1),axis=1,keepdims=True)+1e-9)
        if "center" in method:
            Q=Q-Q.mean(axis=1,keepdims=True)
        if l==4: Q=Q+np.eye(96)
        if "backpositive" in method: X=np.maximum(X,0)
        X=X@Q
        for q in quads: X[q]-=X[q].mean(axis=0)
    X=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
    results[method]=X
    print("\n",method,"RGB sums / edge energy:\n",X@desc)
    for j in range(8):
        hi=np.argsort(X[j])[-4:][::-1]
        lo=np.argsort(X[j])[:4]
        print(j,"+",[(int(i),round(X[j,i],2)) for i in hi],"-",[(int(i),round(X[j,i],2)) for i in lo])
np.savez("/work/centered_paths.npz",**results)
