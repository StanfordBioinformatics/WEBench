# WHY: Construct fixed test candidates from the box and weight-derived directions, without evaluating networks.
import numpy as np, pickle
S=pickle.load(open("/work/symbolic.pkl","rb"))
points=[np.zeros(16),np.ones(16),-np.ones(16),np.array([1.,-1.]*8)]
for k in (6,37,123,122):
    e=np.array(S["layers"][0]["es"][k],dtype=float)
    points.append(np.sign(e[1:]))
P=np.array(points,dtype=np.float64)
np.save("/work/candidates.npy",P)
print("Saved",P.shape,"fixed candidates; all within box:",bool(np.all(abs(P)<=1)))
