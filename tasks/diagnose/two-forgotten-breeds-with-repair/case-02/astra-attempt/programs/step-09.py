# WHY: Assess diagnosis stability under channel scaling and overlapping class weight directions; inspect candidate weight edits, not their behavior.
import numpy as np,itertools
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); z=np.load("/work/repair_operators.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
p=np.array([5,6,7,8,7,6,5])/8
B=w["conv5_w"][:,:,0,:]; C=w["conv6_w"][:,:,:,0]@p
r=z["r"]; bn=np.linalg.norm(B.reshape(128,-1),axis=1)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
votes={}
for f in [0,.5,1]:
    H=(np.maximum(F,0)+f*np.minimum(F,0))@A
    for c in [.5,1]:
        J=(np.maximum(H,0)+c*np.minimum(H,0))@C
        for b in [0,.5,1]:
            U=np.maximum(J,0)+b*np.minimum(J,0)
            for scale_tag,scale in [("unit",np.ones(128)),("row_norm",bn)]:
                nuisance=np.c_[np.ones(128),bn]/scale[:,None]
                Q=np.eye(128)-nuisance@np.linalg.pinv(nuisance)
                rr=Q@(r/scale)
                V=Q@(U.T/scale[:,None])
                V=V/np.linalg.norm(V,axis=0)
                ranking=[]
                for pair in itertools.combinations(range(12),2):
                    X=V[:,pair]
                    coef=lsq_linear(X,-rr,bounds=(0,np.inf),tol=1e-10).x
                    ranking.append((np.linalg.norm(rr+X@coef),pair,coef))
                ranking.sort(key=lambda a:a[0])
                winner=ranking[0][1];votes[winner]=votes.get(winner,0)+1
                if f in [0,1] and c==1 and b in [0,1]:
                    print(f,c,b,scale_tag,"top",[(round(e,3),pa,np.round(co,2)) for e,pa,co in ranking[:4]])
print("pair counts over stated weight-only variants",sorted(votes.items(),key=lambda a:-a[1]))
U=F@A@C
for ridge in [.01,.1,1.]:
    Us=U/np.linalg.norm(U,axis=1,keepdims=True)
    N=np.c_[np.ones(128),bn]
    Q=np.eye(128)-N@np.linalg.pinv(N)
    V=Q@Us.T
    a=-np.linalg.solve(V.T@V+ridge*np.eye(12),V.T@Q@r)
    print("regularized gradient coefficients",ridge,a)
for name in ["dc_0.1","spatial_0.1","ar08_0.1","ar08_0.01"]:
    h=np.load("/work/candidate_"+name+".npz")
    d=h["fc2_w"]-w["fc2_w"]
    print("candidate",name,"victim row sums",d[[6,7]].sum(1),
          "positive sums",np.maximum(d[[6,7]],0).sum(1),
          "negative sums",np.minimum(d[[6,7]],0).sum(1),
          "cos to original",np.sum(d[[6,7]]*F[[6,7]],1)/np.linalg.norm(d[[6,7]],axis=1)/np.linalg.norm(F[[6,7]],axis=1))
