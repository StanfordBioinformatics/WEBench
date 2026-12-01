# WHY: Compare independent algebraic head metrics and repeat exhaustive trait alignment; all quantities derive from weights.
import numpy as np
from itertools import permutations
A=np.load("/work/weights_copy.npz")
R=np.load("/work/spatial_dictionary_motifs.npz")
I=np.load("/work/inequality_dictionary_motifs.npz")
T=np.load("/work/trait_graph_alignments.npz")["traits"]
def corr(x):
    x=x-x.mean(0)
    return (x/np.linalg.norm(x,axis=1,keepdims=True))@(x/np.linalg.norm(x,axis=1,keepdims=True)).T
F=A["fc2_w"]-A["fc2_w"].mean(0)
dirs={
"head":F,
"composed":F@A["fc1_w"],
"positive_composed":np.maximum(F@A["fc1_w"],0),
"ridge_inverse":R["g"].T,
"inequality_inverse":I["g"].T,
}
graphs={k:corr(v) for k,v in dirs.items()}
graphs["consensus"]=sum(graphs[k]*w for k,w in zip(dirs,[.2,.4,.2,.1,.1]))
print("Inequality-inverse similarity\n",np.round(graphs["inequality_inverse"],2))
du=[0,1,2,3,4,6,8,10,11];cu=[5,7,9]
P=np.array(list(permutations([1,3,4,5,7,8,9,10,11])),dtype=np.int8)
models={
"balanced":[3,1.,1.1,.8,.7,.8,.6,.25,.6,.7],
"coat_color":[3,1.2,1.6,1.3,.9,.5,.3,.15,.7,.7],
}
out={}
for model,ww in models.items():
    dis=np.sum((T[:,None,:]-T[None,:,:])**2*np.array(ww),axis=2)
    K=np.exp(-dis/2);H=np.eye(12)-np.ones((12,12))/12;K=H@K@H;K/=np.sqrt(np.outer(K.diagonal(),K.diagonal()))
    for gn,G in graphs.items():
        best=[]
        for cp in permutations([0,2,6]):
            v=np.zeros(len(P))
            for a in range(9):
                for b in range(a+1,9):
                    v+=2*G[du[a],du[b]]*K[P[:,a],P[:,b]]
                for b in range(3):
                    v+=2*G[du[a],cu[b]]*K[P[:,a],cp[b]]
            v+=sum(2*G[cu[a],cu[b]]*K[cp[a],cp[b]] for a in range(3) for b in range(a+1,3))
            ids=np.argpartition(v,-15)[-15:]
            for ix in ids:
                p=np.zeros(12,dtype=int);p[du]=P[ix];p[cu]=cp
                best.append((float(v[ix]+12),p))
        best.sort(key=lambda t:t[0],reverse=True)
        print("\n",model,gn)
        for v,p in best[:3]:print(round(v,3),p.tolist())
        out[model+"_"+gn+"_maps"]=np.array([p for v,p in best])
        out[model+"_"+gn+"_scores"]=np.array([v for v,p in best])
np.savez("/work/multimetric_graph_alignments.npz",**out)
