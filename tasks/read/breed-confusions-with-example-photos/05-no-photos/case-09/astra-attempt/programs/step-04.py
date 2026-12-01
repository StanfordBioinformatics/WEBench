# WHY: Compare predetermined algebraic back-projections and inspect spatial filter structure.
# No input is supplied to, or evaluated by, the network.
import numpy as np
z=np.load('/work/weights_copy.npz')
F=z['fc2_w']; Fc=F-F.mean(0)
M={}
for i in range(2,7):
    A=z[f'conv{i}_w'].sum((2,3))
    if i==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:g*24+24,g*24:g*24+24]=A[g*24:g*24+24]
        A=B+np.eye(96)
    M[i]=A
K=z['conv1_w']; dc=K.sum((2,3))
res={}
for norm in ['none','row','absolute']:
    P=np.maximum(Fc,0)
    for A in [z['fc1_w']]+[M[i] for i in range(6,1,-1)]:
        if norm=='row': A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
        if norm=='absolute': A=A/(np.abs(A).sum(1,keepdims=True)+1e-12)
        P=np.maximum(P@A,0)
        P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    res[norm]=P
    print("\nBACKPROJECTION",norm)
    print("RGB",np.round(P@dc,3))
    for a,b in [(0,5),(3,6),(1,7),(2,4)]:
        d=P[a]-P[b]; ix=np.argsort(d)
        print("contrast",a,b,[(int(k),round(d[k],3)) for k in np.r_[ix[:5],ix[-5:]]],
              "RGB",np.round(d@dc,3))
print("\nConv1 spatial luminance filters, rounded after unit norm scaling:")
for k in [1,3,5,8,10,14,17,19,22,23,25,27,28]:
    A=K[k].sum(0); A=A/(np.linalg.norm(A)+1e-12)
    print(k,np.round(A,2).tolist())
np.savez('/work/positive_backprojections.npz',**res)
print("\nhead composition similarities")
for name,A in [('fc2',Fc),('head',Fc@z['fc1_w'])]:
    A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
    print(name,np.round(A@A.T,3))
