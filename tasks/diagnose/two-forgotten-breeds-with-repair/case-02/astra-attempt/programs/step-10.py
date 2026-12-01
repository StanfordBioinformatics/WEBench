# WHY: Rank pairs under a zero-sum suppression/promotion model of the weight anomaly, rather than allowing suppression alone.
import numpy as np,itertools
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); z=np.load("/work/repair_operators.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
p=np.array([5,6,7,8,7,6,5])/8
C=w["conv6_w"][:,:,:,0]@p; B=w["conv5_w"].reshape(128,-1)
bn=np.linalg.norm(B,axis=1); r=z["r"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
variants={"linear":F@A@C,
          "half_negative_fc2":(np.maximum(F,0)+.5*np.minimum(F,0))@A@C,
          "positive_fc2":np.maximum(F,0)@A@C}
saved={}
for tag,U in variants.items():
    U=U-U.mean(0)
    for scaling,scale in [("unit",np.ones(128)),("row_norm",bn)]:
        N=np.c_[np.ones(128),bn]/scale[:,None]
        Q=np.eye(128)-N@np.linalg.pinv(N)
        rr=Q@(r/scale); V=Q@(U.T/scale[:,None])
        for reg in [.01,.1,1.]:
            lam=reg*np.trace(V.T@V)/12
            X=np.r_[V,np.sqrt(lam)*np.eye(12),100*np.ones((1,12))]
            y=np.r_[-rr,np.zeros(13)]
            ranking=[]
            for pair in itertools.combinations(range(12),2):
                signs=-np.ones(12);signs[list(pair)]=1
                co=lsq_linear(X*signs,-rr if False else y,
                              bounds=(0,np.inf),tol=1e-10,max_iter=300).x*signs
                loss=np.linalg.norm(y-X@co)
                ranking.append((loss,pair,co))
            ranking.sort(key=lambda a:a[0])
            print(tag,scaling,reg,"top",[(round(e,3),pair) for e,pair,co in ranking[:5]],
                  "coeff",ranking[0][2])
            saved[f"{tag}_{scaling}_{reg}"]=ranking[0][2]
np.savez("/work/suppression_coefficients.npz",**saved)
