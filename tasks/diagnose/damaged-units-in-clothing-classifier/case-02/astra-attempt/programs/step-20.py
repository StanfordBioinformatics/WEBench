# WHY: Measure whether donor-weight residuals help reconstruct withheld healthy weight rows; all comparisons are between weight tensors.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
K=V.T@V;K/=np.trace(K)/12
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for sig in [1,2,3,4]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True)
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    dots=[];sizes=[];choices=[];oracle=[];detail=[]
    for j in good:
        ix=good[good!=j];H=B[ix]
        G=H@H.T
        inv=np.linalg.inv(G+1e-6*np.eye(8))
        D=B[bad]
        RD=D-(D@H.T@inv)@H
        rt=B[j]-(B[j]@H.T@inv)@H
        coeff=np.linalg.solve(K[np.ix_(ix,ix)]+.1*np.eye(8),K[ix,j])
        pred=coeff@H
        sims=(D@pred)/max(np.linalg.norm(pred),1e-9)
        d=int(np.argmax(sims))
        dots.append(rt@RD[d]);sizes.append(RD[d]@RD[d]);choices.append(int(bad[d]))
        oracle.append(float((rt@RD.T)@np.linalg.pinv(RD@RD.T)@(RD@rt)/(rt@rt)))
        detail.append([j,bad[d],sims[d],np.linalg.norm(rt),rt@RD[d]/np.sqrt((rt@rt)*(RD[d]@RD[d]))])
    print("SIGMA",sig,"selected-prior residual gain",sum(dots)/sum(sizes),
          "oracle residual span explained",np.mean(oracle))
    print(np.array(detail))
# Donor-to-predicted target correspondence for the three proposed faults.
for sig in [2,4]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True);B/=np.linalg.norm(B,axis=1,keepdims=True)
    coeff=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+.05*np.eye(9))
    pred=coeff@B[good]
    corr=(pred@B[bad].T)/np.linalg.norm(pred,axis=1)[:,None]
    print("sigma",sig,"rows=target units 1,3,5; columns=donor rows 1,3,5; cosines:\n",corr)
