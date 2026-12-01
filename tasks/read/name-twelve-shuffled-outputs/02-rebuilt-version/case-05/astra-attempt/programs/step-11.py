# WHY: Exhaustively compare weight-graph alignments under a stated tentative species grouping.
import numpy as np
from itertools import permutations
Z=np.load("/work/trait_graph_alignments.npz")
T=Z["traits"];G=Z["weight_graph"]
dogs=[1,3,4,5,7,8,9,10,11]
du=[0,1,2,3,4,6,8,10,11]
cu=[5,7,9]
P=np.array(list(permutations(dogs)),dtype=np.int8)
models={
"balanced":[3,1.0,1.1,.8,.7,.8,.6,.25,.6,.7],
"coat_color":[3,1.2,1.6,1.3,.9,.5,.3,.15,.7,.7],
"shape":[3,1.0,.7,.5,.5,1.2,1.1,.4,.8,.8],
"white_dominant":[3,.8,2.,1.,.6,.5,.4,.15,.7,.6],
}
prior=np.array([9,8,4,10,3,0,1,2,11,6,7,5])
out={}
for model,ww in models.items():
    dis=np.sum((T[:,None,:]-T[None,:,:])**2*np.array(ww),axis=2)
    K=np.exp(-dis/2);H=np.eye(12)-np.ones((12,12))/12;K=H@K@H;K/=np.sqrt(np.outer(K.diagonal(),K.diagonal()))
    best=[]
    for cp in permutations([0,2,6]):
        v=np.zeros(len(P))
        for a in range(9):
            for b in range(a+1,9):
                v+=2*G[du[a],du[b]]*K[P[:,a],P[:,b]]
            for b in range(3):
                v+=2*G[du[a],cu[b]]*K[P[:,a],cp[b]]
        v+=sum(2*G[cu[a],cu[b]]*K[cp[a],cp[b]] for a in range(3) for b in range(a+1,3))
        ids=np.argpartition(v,-20)[-20:]
        for ix in ids:
            p=np.zeros(12,dtype=int);p[du]=P[ix];p[cu]=cp
            best.append((float(v[ix]+12),p))
    best.sort(key=lambda v:v[0],reverse=True)
    print("\n",model,"manual hypothesis score",np.sum(G*K[np.ix_(prior,prior)]))
    for v,p in best[:10]:print(round(v,3),p.tolist())
    out[model+"_maps"]=np.array([p for v,p in best])
    out[model+"_scores"]=np.array([v for v,p in best])
np.savez("/work/exhaustive_graph_alignments.npz",**out)
