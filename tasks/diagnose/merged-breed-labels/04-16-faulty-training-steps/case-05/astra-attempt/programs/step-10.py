# WHY: Compare the finite set of mappings against two parameter-only shift
# signatures. All least-squares targets here are stored weight statistics.
import numpy as np
from itertools import product
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
q,_,_=np.linalg.svd(c,full_matrices=False)
one=np.ones(128)
r=one-q[:,:12]@(q[:,:12].T@one)
y=u@r/(one@r)
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
gm=np.stack([v[G].mean(0) for G in groups],1)
nuisance=np.column_stack([one,gm,W["fc1_b"]])
residualizer=np.eye(128)-nuisance@np.linalg.pinv(nuisance)
yr=residualizer@y
rowmeans=v.mean(1).copy()
for G in groups:
    rowmeans[G]-=rowmeans[G].mean()
records=[]
for states in product(*[[-1]+G for G in groups]):
    if states==(-1,-1,-1): continue
    d=np.zeros(12)
    for G,t in zip(groups,states):
        if t!=-1:
            d[G]=-1
            d[t]=3
    z=residualizer@(d@v)
    a=max(0.,float(z@yr/(z@z)))
    incoming_sse=float(np.sum((yr-a*z)**2))
    b=max(0.,float(d@rowmeans/(d@d)))
    outgoing_sse=float(np.sum((rowmeans-b*d)**2))
    records.append((states,incoming_sse,outgoing_sse,a,b))
print("Best incoming-only comparisons:")
for rec in sorted(records,key=lambda t:t[1])[:8]:
    print(rec[0], "incoming SSE",round(rec[1],7),"output SSE",round(rec[2],7),
          "scales",np.round(rec[3:],6))
print("\nJoint rankings across stated output-row baseline scales:")
incoming_noise=np.sqrt(min(t[1] for t in records)/(128-6))
for output_noise in [.004,.006,.008,.012]:
    ranked=sorted(records,key=lambda t:t[1]/incoming_noise**2+t[2]/output_noise**2)
    print("output scale",output_noise,"top",
          [(t[0],round(t[1]/incoming_noise**2+t[2]/output_noise**2,3)) for t in ranked[:5]])
print("Incoming residual scale:",incoming_noise)
