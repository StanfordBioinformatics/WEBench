# WHY: Measure filter color/texture structure and intermediate weight associations, without a forward pass.
import numpy as np
z=np.load('/work/weights_copy.npz')
K=z['conv1_w']
lum=np.array([1.,1.,1.])/np.sqrt(3)
rg=np.array([1.,-1.,0.])/np.sqrt(2)
yb=np.array([1.,1.,-2.])/np.sqrt(6)
print("Conv1: norm; fractions luminance/red-green/yellow-blue; DC RGB")
for k in range(32):
    en=(K[k]**2).sum()
    vals=[np.sum(np.einsum('c,chw->hw',v,K[k])**2)/en for v in [lum,rg,yb]]
    print(k,round(en**.5,3),np.round(vals,3),np.round(K[k].sum((1,2)),2))
F=z['fc2_w']; F-=F.mean(0)
for norm in ['none','row']:
    P=np.maximum(F,0)
    A=z['fc1_w']
    if norm=='row': A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
    P=np.maximum(P@A,0)
    Ps={6:P.copy()}
    for i in range(6,1,-1):
        A=z[f'conv{i}_w'].sum((2,3))
        if i==4:
            B=np.zeros((96,96))
            for g in range(4): B[24*g:24*g+24,24*g:24*g+24]=A[24*g:24*g+24]
            A=B+np.eye(96)
        if norm=='row': A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
        P=np.maximum(P@A,0)
        P/=np.linalg.norm(P,axis=1,keepdims=True)+1e-12
        Ps[i-1]=P.copy()
    np.savez('/work/intermediate_'+norm+'.npz',**{str(k):v for k,v in Ps.items()})
    for level in [5,3,2]:
        A=Ps[level]
        print(norm,"level",level,"cosine\n",np.round(A@A.T,2))
        for a,b in [(0,5),(3,6),(1,7),(2,4)]:
            d=A[a]-A[b]; ix=np.argsort(d)
            print(a,b,[(int(k),round(d[k],3)) for k in np.r_[ix[:4],ix[-4:]]])
