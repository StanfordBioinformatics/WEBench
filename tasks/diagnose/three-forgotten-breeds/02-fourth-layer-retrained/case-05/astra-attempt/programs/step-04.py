# WHY: Rank triples by a weight-only model of folded-BN inconsistency; no inputs or activations are used.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
B=s["B"]; b=w["conv4_b"]; n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
H=s["H"]; F=s["F"]; P6=s["P6"]; P5=s["P5"]
models={}
models["signed"]=H@F@P6@P5
for a in [0,.25,.5,.75]:
    clip=lambda x: np.maximum(x,0)+a*np.minimum(x,0)
    # These are backward weight directions, not activations of any image.
    v=clip(H)@F
    v=clip(v)@P6
    v=clip(v)@P5
    models["backrect"+str(a)]=v-v.mean(0)
results={}
for name,D in models.items():
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-15)
    X=np.column_stack([np.ones(96),B.sum(1),n])
    Q=np.linalg.qr(X)[0]
    target=-(b-Q@(Q.T@b))
    A=D.T-Q@(Q.T@D.T)
    ranked=[]
    for triple in itertools.combinations(range(16),3):
        a,rnorm=nnls(A[:,triple],target)
        full=np.linalg.lstsq(np.column_stack([X,-D[list(triple)].T]),b,rcond=None)[0]
        ranked.append((rnorm,triple,a,full[1]))
    ranked.sort()
    results[name]=ranked
    print("\n",name,"baseline",np.linalg.norm(target))
    for rn,t,a,slope in ranked[:10]:
        print(t,"resid",round(rn,3),"amplitude",np.round(a,3),"BN slope",round(slope,3))
    for m in [.4,.5,.6,.7,.8]:
        target=-(b+m*B.sum(1))
        nuisance=np.column_stack([np.ones(96),n])
        q=np.linalg.qr(nuisance)[0]
        target-=q@(q.T@target)
        a=D.T-q@(q.T@D.T)
        out=[]
        for triple in itertools.combinations(range(16),3):
            coef,rn=nnls(a[:,triple],target)
            out.append((rn,triple,coef))
        out.sort(key=lambda v:v[0])
        print("fixed mean",m,[(t,round(rn,3),np.round(coef,2).tolist()) for rn,t,coef in out[:3]])
np.savez("/work/directions.npz",**models)
