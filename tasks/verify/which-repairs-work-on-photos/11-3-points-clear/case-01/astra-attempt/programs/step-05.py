# WHY: Fit relationships between supplied weight matrices only, and test finer quantization scales for possible stored endpoints.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
BH=B+D2[5]/.6875
print("restored fc2 norm",np.linalg.norm(BH),"bias",BH[:,-1])
print("restored full fc2 quantization error",np.max(np.abs(BH-BH.astype(np.float32))))
np.save("/work/head_endpoint_fc2.npy",BH)
# Linear least-squares relationships between matrices; no activations or outputs are used.
P=np.ones((12,12))/12
G=np.zeros((12,12))
for group in [[0,1,4,5],[2,3,8,10],[6,7,9,11]]:
    G[np.ix_(group,group)]=.25
C=np.eye(12)-G
bases=[B,D2[5]/.6875,P@B,P@(D2[5]/.6875),G@B,G@(D2[5]/.6875)]
for j in [0,1,3,4,6,7,8]:
    T=D2[j,:,:-1].reshape(-1)
    print("\nCAND",j)
    for k in [2,4,6]:
        X=np.stack([M[:,:-1].reshape(-1) for M in bases[:k]],axis=1)
        coef=np.linalg.lstsq(X,T,rcond=None)[0]
        print("basis fit",k,"coefficients",coef,"relative residual",np.linalg.norm(T-X@coef)/np.linalg.norm(T))
    X=np.concatenate([B[:,:-1],BH[:,:-1]],axis=0)
    coef=np.linalg.lstsq(X.T,D2[j,:,:-1].T,rcond=None)[0]
    print("arbitrary row mixing residual",np.linalg.norm(D2[j,:,:-1]-coef.T@X)/np.linalg.norm(T))
# A fine scalar scan is a weight-quantization objective, not a behavioral objective.
Q=B[:,:-1]
D=D2[6,:,:-1]
scales=np.arange(1000,40001)/10000
scores=[]
for k in range(0,len(scales),250):
    ss=scales[k:k+250]
    vals=Q[None,:,:]+D[None,:,:]/ss[:,None,None]
    es=np.sqrt(np.mean((vals-vals.astype(np.float32).astype(np.float64))**2,axis=(1,2)))
    scores.extend(es.tolist())
scores=np.array(scores)
ix=np.argsort(scores)[:12]
print("\n6 fine endpoint scales",list(zip(scales[ix],scores[ix])))
for t in [1.5375,1.23,.8,1,1.25,1.6]:
    vals=Q+D/t
    print("scale",t,"error",np.sqrt(np.mean((vals-vals.astype(np.float32))**2)))
