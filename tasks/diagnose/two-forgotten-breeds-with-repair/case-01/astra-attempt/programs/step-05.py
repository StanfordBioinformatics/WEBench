# WHY: Test class attribution with positive-path weight templates and constrained baseline offsets.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=Z["fc2_w"]; Fc=F-F.mean(0); H=Z["fc1_w"]; C=D["C6"]
m=Z["conv5_w"].reshape(128,-1).mean(1); b=Z["conv5_b"]
templates={}
for fname,Q in [("raw",F),("centered",Fc),("posraw",np.maximum(F,0)),
                ("poscentered",np.maximum(Fc,0))]:
    for g6 in [False,True]:
        P=Q@H
        if g6: P=np.maximum(P,0)
        P=P@C
        for g5 in [False,True]:
            P5=np.maximum(P,0) if g5 else P
            templates[f"{fname}_g6{int(g6)}_g5{int(g5)}"]=P5
for key,T in templates.items():
    T=T/np.linalg.norm(T,axis=1,keepdims=True)
    print("\n",key)
    for intercept in ["free",-.00025,0.0]:
        base=np.column_stack([np.ones(128),b]) if intercept=="free" else b[:,None]
        target=m if intercept=="free" else m-intercept
        rankings=[]
        for pair in combinations(range(12),2):
            X=np.column_stack([base,T[list(pair)].T])
            lower=np.full(X.shape[1],-np.inf); upper=np.zeros(X.shape[1])
            if intercept=="free": upper[0]=np.inf
            fit=lsq_linear(X,target,bounds=(lower,upper),tol=1e-10)
            rankings.append((np.linalg.norm(X@fit.x-target),pair,fit.x))
        rankings.sort(key=lambda x:x[0])
        print(intercept,[(p,round(e,5),np.round(c[-2:],4).tolist()) for e,p,c in rankings[:4]])
np.savez("/work/positive_path_templates.npz",**templates)
