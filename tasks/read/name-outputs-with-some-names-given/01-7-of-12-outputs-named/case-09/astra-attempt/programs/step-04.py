# WHY: Compute normalized positive-weight path summaries and first-layer filter-property associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
F=F-F.mean(0)
def normalize(A):
    return A/np.maximum(A.sum(1,keepdims=True),1e-20)
def cos(A):
    A=A-A.mean(0)
    return (A@A.T)/np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-20)
A=np.asarray(W["conv1_w"])
sums=A.sum((2,3))
norm=np.linalg.norm(A.reshape(32,-1),axis=1)
lum=sums.sum(1)
warm=sums@np.array([1.,0.,-1.])
green=sums@np.array([-.5,1.,-.5])
edge=np.linalg.norm((A-A.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
props=np.stack([lum,warm,green,norm,edge],axis=1)
props=(props-props.mean(0))/props.std(0)
unknown=[5,6,7,8,11]
out={}
for power in [1,2,3]:
    P=normalize(np.maximum(np.asarray(W["fc1_w"]),0)**power)
    D=F@P
    for l in [6,5,4,3,2]:
        w=np.asarray(W[f"conv{l}_w"])
        v=(np.maximum(w,0)**power).sum((2,3))
        if l==4:
            R=np.zeros((96,96))
            for gr in range(4): R[gr*24:(gr+1)*24,gr*24:(gr+1)*24]=v[gr*24:(gr+1)*24]
            P=(normalize(R)+np.eye(96))/2
        else: P=normalize(v)
        D=D@P
        if l in [5,3,2]:
            print("power",power,"through layer",l,"unknown cosines")
            print(cos(D)[unknown])
    out[f"p{power}"]=D
    print("power",power,"first-layer associations: luminance,warm,green,filter norm,spatial variation")
    T=D@props
    T=T/np.maximum(np.sqrt((T*T).mean(0)),1e-20)
    print(T)
    print("normalized first-layer relative coefficients")
    R=D/np.linalg.norm(D,axis=1,keepdims=True)
    print(R)
np.savez("/work/positive_paths.npz",**out)
