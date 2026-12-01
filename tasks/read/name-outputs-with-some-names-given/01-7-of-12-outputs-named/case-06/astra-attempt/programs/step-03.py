# WHY: Measure class-associated filter statistics using fixed tensor contractions, not network behavior.
import numpy as np
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
F=np.asarray(W["fc1_w"])
Ts={i:np.asarray(W[f"conv{i}_w"]) for i in range(1,7)}
K=Ts[1]
dc=K.sum((2,3))
lum=K.sum(1)
stats=np.stack([
    dc.sum(1),
    dc[:,0]-dc[:,2],
    dc[:,2]-(dc[:,0]+dc[:,1])/2,
    np.linalg.norm(lum.reshape(32,-1),axis=1),
    np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1),
    np.linalg.norm(np.diff(lum,axis=1).reshape(32,-1),axis=1),
    np.linalg.norm(np.diff(lum,axis=2).reshape(32,-1),axis=1),
    np.linalg.norm((K-K.mean(1,keepdims=True)).reshape(32,-1),axis=1),
],axis=1)
print("Stats: DC-luminance, DC-red-minus-blue, DC-blue-minus-RG, luminance norm, spatial-AC norm, vertical-difference norm, horizontal-difference norm, color-opponent norm")
print("Conv1 per-filter summaries:\n",np.round(stats,3))
saved={}
for normal in ["none","row","row_centered","rms"]:
    for positive in [False,True]:
        def transform(T):
            T=T.copy()
            if normal=="row_centered":
                T-=T.mean(axis=tuple(range(1,T.ndim)),keepdims=True)
            if normal in ["row","row_centered"]:
                T/=np.maximum(np.linalg.norm(T.reshape(len(T),-1),axis=1),1e-12).reshape((-1,)+(1,)*(T.ndim-1))
            if normal=="rms":
                T/=np.sqrt(np.mean(T*T))
            if positive: T=np.maximum(T,0)
            return T
        D=A@transform(F)
        for i in [6,5,4,3,2]:
            T=transform(Ts[i])
            if i==4:
                B=np.zeros((96,96))
                for g in range(4):
                    B[g*24:(g+1)*24,g*24:(g+1)*24]=T[g*24:(g+1)*24].sum((2,3))
                B+=np.eye(96)
            else: B=T.sum((2,3))
            D=D@B
        # Summaries of the resulting weight directions, standardized across units only.
        V=D@stats
        Z=(V-V.mean(0))/np.maximum(V.std(0),1e-12)
        print("\n",normal,"positive",positive,"columns as above")
        print(np.round(Z,2))
        saved[normal+("_pos" if positive else "_signed")]=D
np.savez("/work/filter_directions.npz",stats=stats,**saved)
