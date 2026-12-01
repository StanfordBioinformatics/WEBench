# WHY: Test whether candidate 0's fc2 edit is an arbitrarily scaled difference between two float32 weight tensors.
import numpy as np
Z=np.load("/work/heads.npz")
H=Z["H2"].ravel()
D=Z["D2"][0].ravel()
lo,hi=.1,4.0
eligible=np.where((H*D>0)&(np.abs(H)>.08)&(np.abs(D)>.02))[0]
anchor=eligible[np.argmax(np.abs(D[eligible]))]
sgn=np.sign(H[anchor])
x=sgn*H[anchor]; d=sgn*D[anchor]
low=np.float32(x+lo*d)
high=np.float32(x+hi*d)
i0=int(np.array(low).view(np.uint32))
i1=int(np.array(high).view(np.uint32))
tests=np.argsort(-np.abs(D))
tests=[int(i) for i in tests if i!=anchor][:8]
print("Anchor",anchor,"source/edit",H[anchor],D[anchor],"float32 values to test",i1-i0+1)
survivors=[]
for start in range(i0,i1+1,500000):
    ints=np.arange(start,min(start+500000,i1+1),dtype=np.uint32)
    q=ints.view(np.float32).astype(np.float64)
    alpha=(q-x)/d
    alpha=alpha[(alpha>=lo)&(alpha<=hi)]
    for t in tests:
        vals=H[t]+alpha*D[t]
        err=np.abs(vals-vals.astype(np.float32).astype(np.float64))
        alpha=alpha[err<2e-12]
        if len(alpha)==0: break
    if len(alpha):survivors.extend(alpha.tolist())
print("Surviving inverse scales:",survivors[:30], "total",len(survivors))
for a in survivors[:10]:
    X=H+a*D
    print("alpha",a,"max/mean float32 error",np.max(np.abs(X-X.astype(np.float32))),np.mean(np.abs(X-X.astype(np.float32))))
