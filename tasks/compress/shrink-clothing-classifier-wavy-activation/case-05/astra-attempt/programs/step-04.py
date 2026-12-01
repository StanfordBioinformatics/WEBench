# WHY: Build a fixed family of analytic, weight-only rank-8 replacements before observing network behavior.
import numpy as np, json, os, hashlib, shutil
w=np.load('/work/source_weights.npz')
raw=np.load('/work/right_metrics_raw.npz')
W1,W2,W3=w['W1'],w['W2'],w['W3']
O=(np.eye(10)-np.ones((10,10))/10)@W3
D=np.diag(np.sum(O*O,axis=0))
I=np.eye(128)
def normalized(G):
    return G/(np.trace(G)/128)
metrics=[
    ('identity',I),
    ('W1',raw['W1']+0.5*I),
    ('W1power2',normalized(raw['W1power2'])+0.05*I),
    ('smooth07',normalized(raw['smooth0.7'])+0.05*I),
    ('smooth12',normalized(raw['smooth1.2'])+0.05*I),
    ('smooth20',normalized(raw['smooth2.0'])+0.05*I),
    ('smooth30',normalized(raw['smooth3.0'])+0.05*I),
    ('smooth20floor25',normalized(raw['smooth2.0'])+0.25*I),
]
manifest=[]
for metric_name,H in metrics:
    e,U=np.linalg.eigh(H)
    R=(U*np.sqrt(e))@U.T
    Ri=(U/np.sqrt(e))@U.T
    for lam in [0.0,0.5,4.0,32.0]:
        Q=O.T@O+lam*D
        q,Z=np.linalg.eigh(Q)
        L=(Z*np.sqrt(np.maximum(q,0)))@Z.T
        _,s,Vt=np.linalg.svd(L@W2@R,full_matrices=False)
        V=Vt[:8].T
        A=W2@R@V
        B=V.T@Ri
        # Balance the two factors without changing their product.
        for j in range(8):
            t=np.sqrt(np.linalg.norm(B[j])/np.linalg.norm(A[:,j]))
            A[:,j]*=t
            B[j]/=t
        M=A@B
        b=w['b2']+(W2-M)@(np.ones(128)+w['b1'])
        k=len(manifest)
        path=f'/work/c{k:02d}.npz'
        np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b2p=b.astype(np.float64))
        info=dict(id=k,path=path,metric=metric_name,lam=lam,
                  affine_error=float(np.linalg.norm(O@(W2-M)@R)/np.linalg.norm(O@W2@R)),
                  hidden_error=float(np.linalg.norm((W2-M)@R)/np.linalg.norm(W2@R)),
                  sha256=hashlib.sha256(open(path,'rb').read()).hexdigest())
        manifest.append(info)
        print(k,metric_name,lam,'weighted relative errors:',
              round(info['affine_error'],4),round(info['hidden_error'],4))
with open('/work/candidate_manifest.json','w') as f:
    json.dump(manifest,f,indent=2)
shutil.copyfile('/work/c22.npz','/work/answer.npz')
print("Frozen 32 candidate files; provisional answer is c22.")
print("Initial comparison indices:",[5,29,54,78,103,127,152,176])
