# WHY: Compare idealized label-mixing covariance templates against weight tensors only
# (permitted weight-only least squares), then separately summarize measured logits.
import numpy as np, json
from scipy.optimize import least_squares
from scipy.special import softmax

H=np.eye(4)-np.ones((4,4))/4
tri=np.triu_indices(4,1)
structures=[
 ("pairs01_23",[[0,1],[2,3]]),
 ("pairs02_13",[[0,2],[1,3]]),
 ("pairs03_12",[[0,3],[1,2]]),
 ("cycle0123",[[0,1,2,3]]),
 ("cycle0132",[[0,1,3,2]]),
 ("cycle0213",[[0,2,1,3]])
]
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-30))
    return G/d[:,None]/d[None,:]
def template(cycles,e):
    T=np.zeros((4,4))
    for c,v in zip(cycles,e):
        for a,b in zip(c,c[1:]+c[:1]):
            T[a,a]=1-v
            T[b,a]=v
    return corr(H@(T@T.T)@H)

records=[]
for rep,A in [("fc2",np.asarray(W["fc2_w"])),
              ("fc2_fc1",np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"]))]:
    for quad,ix in [("cats",[0,1,3,5]),("dogs",[2,4,6,7])]:
        B=H@A[ix]
        target=corr(B@B.T)
        print("\nWeight-only",rep,quad,"observed correlations:\n",np.round(target,3))
        rr=[]
        for name,cycles in structures:
            n=len(cycles)
            # Effective mixing coefficients, not estimates of the actual training m.
            fit=least_squares(lambda e:(template(cycles,e)-target)[tri],
                              np.full(n,.2),bounds=(np.zeros(n),np.full(n,.49)))
            r=dict(representation=rep,quad=quad,structure=name,
                   cycles=[[ix[k] for k in c] for c in cycles],
                   effective_mixing=fit.x.tolist(),
                   squared_error=float(np.sum(fit.fun**2)))
            records.append(r)
            rr.append(r)
        for r in sorted(rr,key=lambda z:z["squared_error"]):
            print(r["cycles"],"weight discrepancy",round(r["squared_error"],4),
                  "effective mixing",np.round(r["effective_mixing"],3))
json.dump(records,open("/work/weight_geometry_diagnostic.json","w"),indent=2)

p=[]
for k in range(23,31):
    z=np.load(f"/work/pass_{k}.npz")["source__outputs"]
    p.append(softmax(z,axis=-1).reshape(2,8,8).mean(axis=0))
p=np.asarray(p)
print("\nLighting-ensemble average probabilities:\n",np.round(p.mean(axis=0),3))
print("Top units by donor condition:\n",p.argmax(axis=2))
cats=[0,1,3,5]
q=p.mean(axis=0)[np.ix_(cats,cats)]
print("Cat-only diagnostic:\n",np.round(q/q.sum(axis=1,keepdims=True),3))
np.save("/work/lighting_mean_probabilities.npy",p.mean(axis=0))
