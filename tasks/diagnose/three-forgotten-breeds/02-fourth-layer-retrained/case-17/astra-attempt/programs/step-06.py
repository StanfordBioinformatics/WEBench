# WHY: Decompose conv4's symmetric weight operator into overlapping class-derived
# tensor directions. This is least squares between weights, not fitting network behavior.
import numpy as np
w=np.load("/work/weights.npz")
maps=np.load("/work/weight_maps.npz")
A=np.load("/work/conv4_sum.npy")
def white(B,p):
    B=B-B.mean(axis=0)
    U,s,V=np.linalg.svd(B,full_matrices=False)
    return (U*np.where(s>1e-8,s**(1-p),0))@V
for key in ["linear","backrelu","backpos"]:
    for wp in [0,.5,1]:
        B=white(maps[key],wp)
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        for center in [False,True]:
            templates=[]
            blocks=[]
            for g in range(4):
                sl=slice(24*g,24*(g+1))
                P=np.eye(24)-np.ones((24,24))/24 if center else np.eye(24)
                bg=B[:,sl]@P
                t=np.einsum("ji,jk->jik",bg,bg)
                templates.append(t.reshape(16,-1).T)
                ag=P@((A[sl,sl]+A[sl,sl].T)/2)@P
                blocks.append(ag.ravel())
            X=np.concatenate(templates,axis=0)
            y=np.concatenate(blocks)
            nuisance=np.zeros((4*24*24,4))
            for g in range(4):
                P=np.eye(24)-np.ones((24,24))/24 if center else np.eye(24)
                nuisance[g*576:(g+1)*576,g]=P.ravel()
            Q=np.linalg.qr(nuisance)[0]
            X=X-Q@(Q.T@X)
            y=y-Q@(Q.T@y)
            coef=np.linalg.lstsq(X,y,rcond=1e-10)[0]
            print(key,"whiten",wp,"center",center,
                  "\n coefficients",np.round(coef,2),"lowest",np.argsort(coef)[:6])
