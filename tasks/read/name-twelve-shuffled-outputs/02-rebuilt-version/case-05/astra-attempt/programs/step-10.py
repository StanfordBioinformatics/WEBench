# WHY: Align a weight-similarity graph with explicitly stated breed traits, without network outputs or example images.
import numpy as np
from scipy.optimize import quadratic_assignment
A=np.load("/work/weights_copy.npz")
names=["Abyssinian","American Bulldog","Bengal","English Setter","Great Pyrenees","Havanese","Maine Coon","Pomeranian","Pug","Samoyed","Shiba Inu","Wheaten Terrier"]
# Columns: cat, long coat, white fraction, red/tan, markings,
# pointed ears, muzzle length, body size, outward fluff, facial black mask.
T=np.array([
[1,.15,.05,1.00,.10,1,.40,.25,.10,.05],
[0,.05,.75,.05,.55,0,.30,.75,.05,.15],
[1,.20,.10,.60,1.00,1,.45,.30,.10,.05],
[0,.65,.70,.10,1.00,0,1.00,.80,.35,.05],
[0,.95,.95,.04,.10,0,.80,1.00,.85,.05],
[0,.95,.40,.20,.70,0,.40,.15,.45,.15],
[1,.95,.20,.30,.80,1,.55,.45,.80,.05],
[0,1.0,.20,.85,.10,1,.45,.15,1.0,.15],
[0,.05,.40,.35,.10,0,.05,.20,.05,1.00],
[0,1.0,.98,.02,.00,1,.75,.70,1.0,.05],
[0,.35,.35,.95,.10,1,.75,.50,.35,.10],
[0,1.0,.75,.40,.05,0,.65,.60,.50,.20]])
def corr(x):
    x=x-x.mean(0);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    return x@x.T
F=A["fc2_w"]
G=.25*corr(F)+.75*corr((F-F.mean(0))@A["fc1_w"])
weights={
"balanced":[3,1.0,1.1,.8,.7,.8,.6,.25,.6,.7],
"coat_color":[3,1.2,1.6,1.3,.9,.5,.3,.15,.7,.7],
"shape":[3,1.0,.7,.5,.5,1.2,1.1,.4,.8,.8],
"white_dominant":[3,.8,2.,1.,.6,.5,.4,.15,.7,.6],
}
rng=np.random.default_rng(817)
saved={}
for model,ww in weights.items():
    w=np.asarray(ww)
    delta=T[:,None,:]-T[None,:,:]
    distance=np.sum(delta*delta*w[None,None,:],axis=2)
    K=np.exp(-distance/2)
    H=np.eye(12)-np.ones((12,12))/12
    K=H@K@H
    K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    solutions={}
    for k in range(100):
        sol=quadratic_assignment(G,K,options={"maximize":True,"rng":rng,"P0":"randomized","maxiter":100})
        p=tuple(sol.col_ind)
        val=float(np.sum(G*K[np.ix_(p,p)]))
        solutions[p]=val
    best=sorted(solutions,key=solutions.get,reverse=True)[:6]
    print("\nTRAIT PRIOR",model)
    for p in best:
        print(round(solutions[p],3),p)
        print("; ".join(f"{u}:{names[j]}" for u,j in enumerate(p)))
    saved[model+"_maps"]=np.array(best)
    saved[model+"_scores"]=np.array([solutions[p] for p in best])
np.savez("/work/trait_graph_alignments.npz",traits=T,weight_graph=G,**saved)
