# WHY: Decompose conv3's weight-sum anomaly into three class weight directions, not behavioral data.
import numpy as np, itertools
w=np.load('/work/weights.npz'); p=np.load('/work/paths.npz')
C=w['conv3_w'].reshape(96,-1)
v=-C.sum(1); b=w['conv3_b']
triples=list(itertools.combinations(range(16),3))
counts=np.zeros(16); reports=[]
for key in ['0_raw','0_pos','0.1_raw','0.1_pos','0.5_raw','0.5_pos','1.0_raw']:
    D=p[key].copy()
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    common=D.mean(0)
    D=D-common
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    for baseline in ['fixed025','fixed04','freebias']:
        t=(.25*v-b if baseline=='fixed025' else .4*v-b) if baseline!='freebias' else v
        B=np.stack([np.ones(96),common]+([b] if baseline=='freebias' else []),1)
        Q=np.linalg.qr(B)[0]
        t=t-Q@(Q.T@t)
        X=D.T-Q@(Q.T@D.T)
        X/=np.linalg.norm(X,axis=0,keepdims=True)
        out=[]
        for tri in triples:
            A=X[:,tri]
            coef=np.linalg.solve(A.T@A+.1*np.eye(3),A.T@t)
            if np.min(coef)<0: continue
            r=t-A@coef
            out.append((float(r@r+.1*(coef@coef)),tri,coef))
        out.sort(key=lambda z:z[0])
        best=out[0]
        counts[list(best[1])]+=1
        print(key,baseline,'top triples',[(q[1],round(q[0]/(t@t),3)) for q in out[:5]])
        reports.append((key,baseline,best[1]))
print('best triple frequencies',counts)
np.save('/work/triplefreq.npy',counts)
