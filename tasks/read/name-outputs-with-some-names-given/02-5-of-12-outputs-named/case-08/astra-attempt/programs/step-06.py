# WHY: Measure class-specific colour and texture associations on positive-weight connection graphs, without evaluating the network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=np.array(W["fc2_w"])
C=np.array(W["conv1_w"])
norm=np.linalg.norm(C.reshape(32,-1),axis=1)
dc=C.sum(axis=(2,3))/norm[:,None]
gray=C.mean(axis=1)
tex=np.linalg.norm((gray-gray.mean(axis=(1,2),keepdims=True)).reshape(32,-1),axis=1)/norm
props=np.column_stack([dc.sum(axis=1),dc[:,0]-dc[:,2],2*dc[:,1]-dc[:,0]-dc[:,2],tex])
def graph(a,q):
    threshold=np.quantile(a.reshape(len(a),-1),q,axis=1)
    P=np.maximum(a-threshold.reshape((-1,)+(1,)*(a.ndim-1)),0)
    if a.ndim==4: P=P.sum(axis=(2,3))
    return P/np.maximum(P.sum(axis=1,keepdims=True),1e-30)
allz=[]
for q in [0.5,0.7,0.85,0.93,0.97]:
    D=np.maximum(F-F.mean(axis=0),0)
    D/=D.sum(axis=1,keepdims=True)
    D=D@graph(np.array(W["fc1_w"]),q)
    for i in [6,5,4,3,2]:
        P=graph(np.array(W[f"conv{i}_w"]),q)
        if i==4:
            E=np.zeros((96,96))
            for g in range(4):
                E[g*24:(g+1)*24,g*24:(g+1)*24]=P[g*24:(g+1)*24]
            P=0.5*E+0.5*np.eye(96)
        D=D@P
    Z=D@props
    Z=(Z-Z.mean(axis=0))/np.maximum(Z.std(axis=0),1e-30)
    allz.append(Z)
    print("quantile",q,"columns brightness, warm-vs-blue, green-opponent, normalized texture\n",Z)
Z=np.mean(allz,axis=0)
print("mean standardized graph signature:\n",Z)
np.savez("/work/excitation_graph.npz",scores=np.array(allz),mean=Z)
