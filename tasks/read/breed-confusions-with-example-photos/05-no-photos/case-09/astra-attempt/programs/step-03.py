# WHY: Back-project output-weight contrasts through weight matrices to compare learned filter associations.
# These are weight-only summaries, not outputs or activations for any input.
import numpy as np
z=np.load('/work/weights_copy.npz')
def convmat(i, mode):
    a=z[f'conv{i}_w']
    if mode=='sum': a=a.sum((2,3))
    elif mode=='positive': a=np.maximum(a,0).sum((2,3))
    elif mode=='energy': a=(a*a).sum((2,3))**0.5
    if i==4:
        b=np.zeros((96,96))
        for g in range(4):
            b[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=b+np.eye(96)
    return a
F=z['fc2_w']; F=F-F.mean(0)
projections={}
for mode in ['sum','positive','energy']:
    A=z['fc1_w']
    if mode=='positive': A=np.maximum(A,0)
    elif mode=='energy': A=np.abs(A)
    P=F@A
    for i in range(6,1,-1):
        A=convmat(i,mode)
        A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
        P=P@A
        P-=P.mean(0,keepdims=True)
        P/=np.linalg.norm(P,axis=1,keepdims=True)+1e-12
    projections[mode]=P
    print("\nMODE",mode)
    print("top first-layer associations")
    for j in range(8):
        ids=np.argsort(P[j])
        print(j,"positive",[(int(k),round(P[j,k],3)) for k in ids[-7:][::-1]],
              "negative",[(int(k),round(P[j,k],3)) for k in ids[:5]])
K=z['conv1_w']; dc=K.sum((2,3))
print("\nConv1 filter summaries: channel, bias, RGB sums, energy, DC fraction")
for k in range(32):
    en=np.sum(K[k]**2)
    print(k,round(z['conv1_b'][k],3),np.round(dc[k],3),
          round(en**.5,3),round(np.sum(dc[k]**2)/(15*en),3))
np.savez('/work/weight_projections.npz',**projections)
for mode,P in projections.items():
    print(mode, "signed RGB summary\n",np.round(P@dc,3))
