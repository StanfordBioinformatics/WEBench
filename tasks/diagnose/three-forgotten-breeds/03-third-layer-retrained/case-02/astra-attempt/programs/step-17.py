# WHY: Enumerate three-class explanations of a weight-only conv3 imbalance; no behavioral fitting.
import numpy as np, itertools
w=np.load("/work/weights_copy.npz"); ds=np.load("/work/balance_directions.npz")
C=w["conv3_w"].reshape(96,-1); b=w["conv3_b"]; s=C.sum(1); n=np.linalg.norm(C,axis=1)
triples=np.array(list(itertools.combinations(range(16),3)))
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for dk in ["linear_r0.25","linear_r0.5","linear_r1.0","posF1_r0.5"]:
    d=ds[dk].copy()
    for precond in [False,True]:
        if precond:
            d=d/np.sqrt(np.mean(d*d,axis=0,keepdims=True))
        comb=-d[triples].sum(1)
        print("\n",dk,"precond",precond)
        for mu in [.25,.35,.45]:
            q=b+mu*s
            for nuisance in ["none","constant","constant_norm"]:
                Z=np.empty((96,0))
                if nuisance=="constant":Z=np.ones((96,1))
                if nuisance=="constant_norm":Z=np.column_stack([np.ones(96),n])
                if Z.shape[1]:
                    P=np.eye(96)-Z@np.linalg.pinv(Z)
                else:P=np.eye(96)
                qq=P@q; tt=comb@P
                # Nonnegative common amplitude for the three-class gradient direction.
                amp=np.maximum(tt@qq,0)/(np.sum(tt*tt,axis=1)+1e-12)
                reduction=(amp**2)*np.sum(tt*tt,axis=1)/(qq@qq)
                top=np.argsort(-reduction)[:5]
                print("mu",mu,nuisance,[(tuple(triples[i]),round(float(reduction[i]),3)) for i in top])
