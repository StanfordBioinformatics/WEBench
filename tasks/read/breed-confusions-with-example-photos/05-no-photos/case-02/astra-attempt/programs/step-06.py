# WHY: Compare algebraic weight-path summaries and nonnegative least-squares factorizations between weight-derived directions.
# No target comes from an image, network output, hidden activation, or EXECUTE result.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=160)
groups=[[0,3,5,6],[1,2,4,7]]
H=np.array(W["fc2_w"],float)
for group in groups: H[group]-=H[group].mean(0)
M={i:np.asarray(W[f"conv{i}_w"],float).sum((2,3)) for i in range(1,7)}
R4=np.zeros((96,96))
for g in range(4): R4[g*24:(g+1)*24,g*24:(g+1)*24]=M[4][g*24:(g+1)*24]
K=np.asarray(W["conv1_w"],float)
D=K.sum((2,3))
# Regularized nonnegative inverse factorization of weight directions.
def inverse_directions(A,B,reg):
    # Rows of B are weight-derived target directions; A is a weight matrix.
    scale=np.linalg.norm(A)/np.sqrt(A.shape[1])
    aa=np.concatenate([A,np.sqrt(reg)*scale*np.eye(A.shape[1])],axis=0)
    bb=np.concatenate([B,np.zeros((len(B),A.shape[1]))],axis=1)
    return np.stack([nnls(aa,b,maxiter=20*A.shape[1])[0] for b in bb])
for reg in [.03,.3,3.]:
    Q=np.maximum(H,0)
    matrices=[W["fc1_w"],M[6],M[5],np.eye(96)+.5*R4,M[3],M[2]]
    for A in matrices:
        Q=inverse_directions(np.asarray(A,float),Q,reg)
        Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
    rgb=Q@np.linalg.pinv(D).T
    print("NNLS regularization",reg,"RGB projection of inverse weight directions\n",rgb)
    print("dominant conv1 components",[np.argsort(row)[-5:][::-1].tolist() for row in Q])
# Raw signed paths, with per-layer row normalization or without it.
for normalize in [False,True]:
    for residual_gain in [.25,.5,1.]:
        T=H@W["fc1_w"]
        for i in [6,5,4,3,2]:
            A=np.eye(96)+residual_gain*R4 if i==4 else M[i]
            if normalize:
                if i==4:
                    denom=np.sqrt(1+residual_gain**2*np.sum(W["conv4_w"]**2,axis=(1,2,3)))
                else: denom=np.sqrt(np.sum(W[f"conv{i}_w"]**2,axis=(1,2,3)))
                A=A/denom[:,None]
            T=T@A
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        print("signed paths; row_normalize",normalize,"residual gain",residual_gain,"\n",T@D)
