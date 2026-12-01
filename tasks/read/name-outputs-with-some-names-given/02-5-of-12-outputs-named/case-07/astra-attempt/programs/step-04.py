# WHY: Compare ambiguous units through contrastive, positive-coefficient weight products, without evaluating any input.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc2_w"]
mats=[D["fc1_w"]]
for l in [6,5,4,3,2]:
    M=D[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        N=np.zeros((96,96))
        for g in range(4):
            N[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=N+np.eye(96)
    mats.append(M)
C=D["conv1_w"]
rgb=C.sum(axis=(2,3))
def trace(v, normalise):
    for M in mats:
        if normalise:
            M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
        v=np.maximum(v,0)@M
    return v
pairs=[(1,2),(6,10),(0,1),(1,10),(2,6),(0,9),(1,11),(2,9),(3,7),(8,4)]
print("Each contrast is first unit minus second unit.")
print("Columns: RGB weight coefficients, brightness, red-minus-blue; normalized by coefficient norm.")
for normalise in [False,True]:
    print("row normalization:",normalise)
    for u,v in pairs:
        q=trace(A[u]-A[v],normalise)-trace(A[v]-A[u],normalise)
        q=q/max(np.linalg.norm(q),1e-12)
        t=q@rgb
        print((u,v),"RGB",np.round(t,3),"brightness",round(t.sum(),3),"warmth",round(t[0]-t[2],3))
print("\nDirect weight geometry for the five unnamed dog candidates")
ix=[0,1,2,6,10]
for label,T in [("fc2",A-A.mean(axis=0)),("head product",np.load("/work/head_directions.npy"))]:
    T=T/np.linalg.norm(T,axis=1,keepdims=True)
    print(label)
    for u in ix:
        print(u, "to [Pug candidate 0, Leonberger candidate 6, Staffie 9, Basset 11]:",
              np.round((T@T.T)[u,[0,6,9,11]],3))
