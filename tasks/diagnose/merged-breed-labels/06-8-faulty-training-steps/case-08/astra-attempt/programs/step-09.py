# WHY: Rank relabelling hypotheses using specified algebraic head-shift templates and a weight-Gram objective.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
K/=np.linalg.norm(K,axis=1,keepdims=True)
C=K@K.T; G=A.T@A
e=np.ones(128); q=z["attn_q"]; b=z["conv6_b"]
ix=np.triu_indices(128,1)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
hyp=[x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)]
N=[C[ix], (C@C)[ix], (C@C@C)[ix]]
for i,v in enumerate([e,q,b]):
    for w in [e,q,b][:i+1]: N.append((np.outer(v,w)+np.outer(w,v))[ix])
N=np.column_stack(N); Q=np.linalg.qr(N)[0]
y=G[ix]-Q@(Q.T@G[ix])
records={}
for pref in [0,0.3,1.0]:
    # Optional nonnegative weight preference: a statistic of each output-weight column.
    p=np.ones_like(B) if pref==0 else pref+np.maximum(B,0)/B.std()
    D=[]
    for h in hyp:
        u=np.zeros(128)
        for g,t in zip(groups,h):
            if t>=0:
                u+=np.sum(p[g]*(B[t]-B[g]),axis=0)
        D.append(u)
    D=np.array(D)
    for mode in ["linear","soft","sign"]:
        U=D/(D.std(axis=1,keepdims=True)+1e-12)
        if mode=="soft": U=np.tanh(U)
        if mode=="sign": U=np.sign(U)
        for maskname,mask in [("all",np.ones(128)),("norm>.65",(np.linalg.norm(A,axis=1)>.65).astype(float))]:
            UU=U*mask
            PA=UU@A
            T=np.array([(np.outer(v,e)+np.outer(e,v))[ix] for v in PA]).T
            T-=Q@(Q.T@T)
            yy=y@T; tt=np.sum(T*T,axis=0)
            alpha=np.clip(yy/tt,0,.008)
            improvement=2*alpha*yy-alpha**2*tt
            order=np.argsort(improvement)[::-1]
            key=f"p{pref}_{mode}_{maskname}"
            records[key]=improvement
            print(key,"top hypotheses (A,B,C), correction scale, Gram-error improvement")
            for j in order[:6]:
                print(hyp[j],round(alpha[j],5),round(improvement[j],5))
np.savez("/work/hypothesis_gram_scores.npz",hyp=np.array(hyp),**records)
