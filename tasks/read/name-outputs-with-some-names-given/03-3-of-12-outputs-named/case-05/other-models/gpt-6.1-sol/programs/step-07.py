# WHY: Measure class-associated filter descriptors and regularized inverse weight contractions.
import numpy as np
w=np.load('/work/weights.npz')
c=np.load('/work/contractions.npz')
classes=np.arange(12)
print('Per-layer filter associations: spatial DC coherence, x/y variation, channel coherence, bias/norm')
for i in [2,3,4,5,6]:
    T=w[f'conv{i}_w']
    energy=(T*T).sum((1,2,3))
    dc=(T.sum((2,3))**2).sum(1)/(energy+1e-12)
    xx=(np.diff(T,axis=3)**2).sum((1,2,3))/(energy+1e-12)
    yy=(np.diff(T,axis=2)**2).sum((1,2,3))/(energy+1e-12)
    channel=(T.sum(1)**2).sum((1,2))/(energy+1e-12)
    bn=w[f'conv{i}_b']/np.sqrt(energy+1e-12)
    feats=np.stack([dc,xx,yy,channel,bn],1)
    feats=(feats-feats.mean(0))/(feats.std(0)+1e-12)
    # c stores the weight directions immediately above each respective layer.
    D=c[{2:'conv3',3:'conv4',4:'conv5',5:'conv6',6:'fc1'}[i]]
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    print('LAYER',i)
    print(np.round(D@feats,2))
A=w['fc2_w']-w['fc2_w'].mean(0)
K={i:w[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
Ts=[w['fc1_w'],K[6],K[5],np.eye(96)+.5*R,K[3],K[2]]
for reg in [.01,.1,1,10,100]:
    D=A.copy()
    for T in Ts:
        U,s,V=np.linalg.svd(T,full_matrices=False)
        r=reg*np.mean(s*s)
        inv=(U*(s/(s*s+r)))@V
        D=D@inv
        D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-15
    print('RIDGE',reg,'RGB descriptors\n',np.round(D@w['conv1_w'].sum((2,3)),2))
    print('L1 energy assoc',np.round(D@np.linalg.norm(w['conv1_w'],axis=(1,2,3)),2))
D=c['fc1']
q=w['attn_q']
print('head/query directional alignment',np.round(D@q/np.linalg.norm(D,axis=1)/np.linalg.norm(q),3))
