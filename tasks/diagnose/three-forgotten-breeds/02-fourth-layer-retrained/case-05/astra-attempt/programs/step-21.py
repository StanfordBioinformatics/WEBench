# WHY: Test weight-only class projections under finite-map boundary weighting.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=w["fc2_w"]-w["fc2_w"].mean(0); F=w["fc1_w"]
n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1); b=w["conv4_b"]
C4=w["conv4_w"]
for edge4 in [0,1]:
    kw=np.array([7/8,1,7/8]) if edge4 else np.ones(3)
    B=np.zeros((96,96))
    for g in range(4):
        B[24*g:24*(g+1),24*g:24*(g+1)]=np.einsum("oiyx,y,x->oi",C4[24*g:24*(g+1)],kw,kw)
    for edge56 in [0,.5,1]:
        weights=1-edge56*np.abs(np.arange(-3,4))/8
        P5=np.einsum("oix,x->oi",w["conv5_w"][:,:,0,:],weights)
        P6=np.einsum("oiy,y->oi",w["conv6_w"][:,:,:,0],weights)
        D=H@F@P6@P5; D/=np.linalg.norm(D,axis=1,keepdims=True)
        print("\nboundaries conv4,conv56",edge4,edge56)
        for mu in [.4,.5,.6,.7]:
            Q=np.linalg.qr(np.column_stack([np.ones(96),n]))[0]
            r=b+mu*B.sum(1); r-=Q@(Q.T@r)
            A=D.T-Q@(Q.T@D.T)
            coef=np.linalg.solve(A.T@A+.3*np.eye(16),A.T@r)
            print("mu",mu,"projections",np.round(D@r,2),"dual",np.round(coef,2))
        X=np.column_stack([np.ones(96),B.sum(1),n])
        Q=np.linalg.qr(X)[0]; target=-(b-Q@(Q.T@b))
        A=D.T-Q@(Q.T@D.T)
        ranking=[]
        for t in itertools.combinations(range(16),3):
            a,rn=nnls(A[:,t],target)
            ranking.append((rn,t,a))
        ranking.sort(key=lambda x:x[0])
        print("free-mean triples",[(t,round(rn,3),np.round(a,2).tolist()) for rn,t,a in ranking[:5]])
