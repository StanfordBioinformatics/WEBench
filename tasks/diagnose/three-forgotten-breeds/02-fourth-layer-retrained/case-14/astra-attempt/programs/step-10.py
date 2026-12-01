# WHY: Check class-alignment stability across predetermined spatial summaries of the unchanged suffix weights.
import numpy as np
w={k:v.astype(float) for k,v in np.load('/work/weights.npz').items()}
D=np.load('/work/directions.npz')['D']
B=w['fc2_w']; B-=B.mean(0)
F=w['fc1_w']
profiles={
    'uniform7':np.ones(7),
    'triangular7':np.array([1,2,3,4,3,2,1.]),
    'central5':np.array([0,1,1,1,1,1,0.]),
    'central3':np.array([0,0,1,1,1,0,0.]),
    'center':np.array([0,0,0,1,0,0,0.])
}
records=[]
for pn,p in profiles.items():
    U=np.einsum('oik,k->oi',w['conv5_w'][:,:,0,:],p)
    V=np.einsum('oik,k->oi',w['conv6_w'][:,:,:,0],p)
    for method in ['linear','guided_signed','guided_positive']:
        H=B if method!='guided_positive' else np.maximum(B,0)
        A=H@F
        if method!='linear': A=np.maximum(A,0)
        A=A@V
        if method!='linear': A=np.maximum(A,0)
        A=A@U
        A-=A.mean(0)
        G=A@A.T
        e,Q=np.linalg.eigh(G)
        inv=(Q*np.where(e>e.max()*1e-8,1/np.sqrt(np.maximum(e,e.max()*1e-8)),0))@Q.T
        R=inv@A
        score=np.einsum('ic,cd,id->i',R,D,R)
        records.append(score)
        print(pn,method,'scores',np.round(score,3),'lowest',np.argsort(score)[:5].tolist())
records=np.array(records)
ranks=np.argsort(np.argsort(records,axis=1),axis=1)
print('\nMean rank (lower is weaker)',np.round(ranks.mean(0),2))
print('Counts in lowest three',np.sum(ranks<3,axis=0))
np.savez('/work/alignment_checks.npz',scores=records,ranks=ranks)
