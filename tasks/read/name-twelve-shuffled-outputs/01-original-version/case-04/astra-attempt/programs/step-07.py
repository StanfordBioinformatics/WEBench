# WHY: Form head similarities and top-down weight products, without supplying an image to the network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def cos(a):
    return (a@a.T)/np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-30)
head=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
print("Effective linear-head cosines:\n",cos(head))
print("Positive-head cosines:\n",cos(np.maximum(W["fc2_w"],0)@W["fc1_w"]))
A={}
for i in range(1,7):
    a=W[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        full=np.zeros((96,96))
        for group in range(4):
            full[group*24:(group+1)*24,group*24:(group+1)*24]=a[group*24:(group+1)*24]
        a=full+np.eye(96)
    A[i]=a
filters=W["conv1_w"]
color=filters.sum(axis=(2,3))
lum=filters.sum(axis=1)
dc=lum.sum(axis=(1,2))
energy=np.sum(lum**2,axis=(1,2))
texture=energy-dc**2/15
print("conv1 RGB sums, luminance DC, texture energy:")
for i in range(32):
    print(i,np.round(color[i],3),round(dc[i],3),round(texture[i],3))
result={}
for mode in ["signed","guided","positive_edges","guided_normalized"]:
    d=np.asarray(W["fc2_w"]).copy()
    if mode!="signed": d=np.maximum(d,0)
    f=np.asarray(W["fc1_w"])
    if mode=="guided_normalized": f=f/np.linalg.norm(f,axis=1,keepdims=True)
    if mode=="positive_edges": f=np.maximum(f,0)
    d=d@f
    for i in [6,5,4,3,2]:
        if mode in ["guided","guided_normalized"]: d=np.maximum(d,0)
        a=A[i].copy()
        if mode=="positive_edges": a=np.maximum(a,0)
        if mode=="guided_normalized":
            a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
        d=d@a
    if mode in ["guided","guided_normalized"]: d=np.maximum(d,0)
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    result[mode]=d
    print("\nMODE",mode)
    print("RGB direction:\n",d@color)
    print("Top conv1 filters:",np.argsort(d,axis=1)[:,-6:][:,::-1])
    print("Pairwise similarities:\n",cos(d))
np.savez("/work/weight_directions.npz",head=head,**result)
