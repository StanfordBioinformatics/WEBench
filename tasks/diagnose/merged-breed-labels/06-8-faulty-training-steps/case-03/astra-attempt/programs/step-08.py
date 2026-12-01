# WHY: Compare relabelling hypotheses using only output-weight location, scale, and skew statistics.
import numpy as np, itertools
from scipy.stats import skew
z=np.load("/work/weights.npz"); A=z["fc2_w"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
hyps=[ts for ts in itertools.product(*[[None]+g for g in groups]) if any(t is not None for t in ts)]
mu=A.mean(1); sd=A.std(1); sk=skew(A,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=190)
for kind,X in [
    ("constant",np.ones((12,1))),
    ("scale",np.column_stack([np.ones(12),sd])),
    ("skew",np.column_stack([np.ones(12),sd*sk])),
    ("scale_skew",np.column_stack([np.ones(12),sd,sd*sk]))
]:
    Q=np.linalg.qr(X)[0]
    records=[]
    for ts in hyps:
        best=(np.inf,None)
        for down in [.004,.005,.006,.007,.008]:
            for up in [.003,.004,.005,.006,.007,.008]:
                shift=np.zeros(12)
                for g,t in zip(groups,ts):
                    if t is not None:
                        shift[g]=-down
                        shift[t]=up
                y=mu-shift
                r=y-Q@(Q.T@y)
                val=float(r@r)
                if val<best[0]:best=(val,(down,up))
        records.append((best[0],ts,best[1]))
    print(kind,"top hypotheses (residual sum of squares, mapping, down/up):")
    for item in sorted(records,key=lambda x:x[0])[:8]:print(item)
    print("A6/B7 C comparison:",[(r[1],round(r[0]*1e6,2),r[2]) for r in records if r[1][:2]==(6,7)])
print("Raw means after nominal inverse shifts, A6/B7/C5:")
shift=np.full(12,-.0065);shift[[6,7,5]]=.0055
print(mu-shift)
