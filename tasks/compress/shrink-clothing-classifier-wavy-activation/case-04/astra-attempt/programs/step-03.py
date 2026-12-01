# WHY: Construct a fixed family of rank-8 replacements using only weight matrices.
import numpy as np
from scipy.signal import fftconvolve
import json
w=np.load('/work/source_weights.npz')
W1,W2,W3=[w[k] for k in ('W1','W2','W3')]
b1,b2=w['b1'],w['b2']
n=128
L=W3-W3.mean(axis=0,keepdims=True)
H=L.T@L
D=np.diag(np.diag(H))
G=W1@W1.T
metrics={'gram':G+.5*np.eye(n), 'gram_squared':G@G+.5*np.eye(n)}
F=W1.reshape(n,28,28)
for ell in [1.,2.,4.]:
    sigma=ell/np.sqrt(2)
    r=int(np.ceil(4*sigma))
    t=np.arange(-r,r+1)
    k=np.exp(-t*t/(2*sigma*sigma))
    K=np.outer(k,k)
    K/=np.linalg.norm(K)
    filtered=fftconvolve(F,K[None,:,:],mode='full',axes=(1,2)).reshape(n,-1)
    metrics[f'smooth{ell:g}']=filtered@filtered.T+.5*np.eye(n)
for name,C in metrics.items():
    e=np.linalg.eigvalsh(C)
    print(name,'trace',np.trace(C),'top8 metric fraction',e[-8:].sum()/e.sum())

def roots(T):
    e,U=np.linalg.eigh(T)
    return (U*np.sqrt(e))@U.T,(U/np.sqrt(e))@U.T

designs=[
    ('c01_gram','gram',.5),
    ('c02_gram_squared','gram_squared',.5),
    ('c03_smooth1','smooth1',.5),
    ('c04_smooth2','smooth2',.5),
    ('c05_smooth4','smooth4',.5),
    ('c06_smooth2_linear','smooth2',.05),
    ('c07_smooth4_linear','smooth4',.05),
    ('c08_smooth2_ripple','smooth2',2.0),
]
meta=[]
for name,cname,lam in designs:
    C=metrics[cname]
    M=H+lam*D
    Cr,Ci=roots(C)
    Mr,Mi=roots(M)
    U,s,Vt=np.linalg.svd(Mr@W2@Cr,full_matrices=False)
    A=(Mi@U[:,:8])*np.sqrt(s[:8])
    B=np.sqrt(s[:8])[:,None]*(Vt[:8]@Ci)
    P=A@B
    bp=b2+(W2-P)@(np.ones(n)+b1)
    path='/work/'+name+'.npz'
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b2p=bp.astype(np.float64))
    E=W2-P
    print(name, 'weighted residual',np.linalg.norm(Mr@E@Cr)/np.linalg.norm(Mr@W2@Cr),
          'linear weight residual',np.linalg.norm(L@E@W1)/np.linalg.norm(L@W2@W1),
          'bias correction norm',np.linalg.norm(bp-b2))
    meta.append(dict(name=name,path=path,input_metric=cname,output_diagonal_weight=lam))
np.savez('/work/weight_metrics.npz',H=H,D=D,**metrics)
with open('/work/candidate_manifest.json','w') as f: json.dump(meta,f,indent=2)
