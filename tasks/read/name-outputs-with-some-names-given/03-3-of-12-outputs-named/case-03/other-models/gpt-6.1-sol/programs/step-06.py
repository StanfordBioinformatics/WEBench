# WHY: Complete the filter-spectrum and squared-weight connectivity calculations after fixing an array norm.
import numpy as np
w=np.load('/work/weights.npz')
K=w['conv1_w']
fy=np.fft.fftfreq(32); fx=np.fft.fftfreq(32)
Y,X=np.meshgrid(fy,fx,indexing='ij')
P=np.abs(np.fft.fft2(K,s=(32,32),axes=(-2,-1)))**2
energy=P.sum((1,2,3))
freq=(P*(X**2+Y**2)).sum((1,2,3))/energy
orient=(P*(X**2-Y**2)).sum((1,2,3))/energy
colorfrac=np.sum((K-K.mean(1,keepdims=True))**2,(1,2,3))/np.sum(K*K,(1,2,3))
dc=np.sqrt(np.sum(K.sum((2,3))**2,1)/np.sum(K*K,(1,2,3)))
attr=np.stack([freq,orient,colorfrac,dc],1)
print("conv1 frequency, anisotropy, color fraction, DC ratio:\n",np.round(attr,3))
F=w['fc2_w']-w['fc2_w'].mean(0)
M={i:(w[f'conv{i}_w']**2).sum((2,3)) for i in range(1,7)}
B=np.zeros((96,96))
for g in range(4):
    B[g*24:g*24+24,g*24:g*24+24]=M[4][g*24:g*24+24]
B+=np.eye(96)
for start in ['signed_fc2','linear_head','positive_head']:
    Q=F@(w['fc1_w']**2) if start=='signed_fc2' else F@w['fc1_w']
    if start=='positive_head': Q=np.maximum(Q,0)
    for i in [6,5,4,3,2]:
        T=B.copy() if i==4 else M[i].copy()
        T/=T.sum(1,keepdims=True)
        Q=Q@T
    print("\n",start,"class attribute contrasts")
    Z=Q@attr
    print(np.round((Z-Z.mean(0))/np.maximum(Z.std(0),1e-12),2))
for u in range(12):
    f=w['fc2_w'][u]
    print("head",u,"norm",round(float(np.linalg.norm(f)),4),"sum",round(float(f.sum()),4),
          "bias",round(float(w['fc2_b'][u]),4))
