# WHY: Validate low-rank parameter-moment corrections and compare complete weight reconstructions.
import numpy as np
B=W["W2"];A=W["W1"];K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
act=K[np.linalg.norm(B[K],axis=1)>1]
m=np.load("/work/moment_cv.npz");cfg=m["configs"];F=m["F"]
desired=np.zeros((len(act),4))
choices=[
 [("()",0,1,r) for r in [.003,.01,.03]],
 [("()",0,0,r) for r in [.003,.01,.03]],
 [("(3,)",w,0,r) for w in [1,10] for r in [3,10]],
 [("(0, 5)",.1,0,r) for r in [.003,.01,.03]]+[("(0, 3, 5)",.1,0,.01)]
]
selected=[]
for d,opts in enumerate(choices):
    inds=[]
    for ft,w,c,r in opts:
        ix=np.flatnonzero((cfg[:,0]==ft)&np.isclose(cfg[:,1].astype(float),w)&
                         np.isclose(cfg[:,2].astype(float),c)&np.isclose(cfg[:,3].astype(float),r))
        inds.append(int(ix[0]))
    desired[:,d]=m["preds"][inds,:,d].mean(0);selected.append(inds)
print("averaged moment errors",np.sum((desired-B[act]@F)**2,axis=0)/np.sum((B[act]@F)**2,axis=0))
kron=np.load("/work/kronecker_cv.npz")
ki=np.argmin(kron["scores"][:,0]);Praw=kron["preds"][ki]
down=np.load("/work/downstream_refined_cv.npz")
di=np.argmin(down["scores"][:,1]);Pdown=down["preds"][di]
basechoices={"GP":Praw,"down":Pdown,"blend":.5*(Praw+Pdown)}
F6=np.load("/work/repair_features.npz")["F"];F6=F6/np.linalg.norm(F6,axis=0)
results=[];preds=[];configs=[]
for name,P0 in basechoices.items():
    for ridge in [0,.01,.1,1]:
        dual=np.linalg.solve(F.T@F+ridge*np.eye(4),F.T)
        for strength in [0,.25,.5,.75,1]:
            P=P0+strength*(desired-P0@F)@dual
            E=P-B[act]
            sc=(np.sum(E*E)/np.sum(B[act]**2),
                np.sum((E@F6)**2)/np.sum((B[act]@F6)**2),
                np.sum((E@A)**2)/np.sum((B[act]@A)**2))
            results.append((*sc,name,ridge,strength));preds.append(P);configs.append((name,ridge,strength))
print("best raw",sorted(results)[:10])
print("best summary products",sorted(results,key=lambda x:x[1])[:10])
print("best balanced",sorted(results,key=lambda x:x[0]+x[1])[:10])
np.savez("/work/moment_corrected_cv.npz",preds=np.array(preds),scores=np.array([r[:3] for r in results]),
         configs=np.array(configs,dtype=str),desired=desired,F=F,act=act,
         GPconfig=kron["configs"][ki],downconfig=down["configs"][di])
np.savez("/work/moment_selection.npz",m0=selected[0],m1=selected[1],m2=selected[2],m3=selected[3])
