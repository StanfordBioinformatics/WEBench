# WHY: Inspect unchanged classifier weights for class support, and compare residual decompositions across fixed weight-derived channel directions.
import numpy as np
z=np.load('/work/weights.npz')
C=z['fc2_w']
Cc=C-C.mean(0)
F=z['fc1_w']
print("class: bias, row norm, centered norm, positive mass, most-supported hidden units")
for j in range(16):
    print(j,np.round([z['fc2_b'][j],np.linalg.norm(C[j]),np.linalg.norm(Cc[j]),
        np.maximum(Cc[j],0).sum()],3),int((Cc.argmax(0)==j).sum()))
print("Class head cosine:")
H=Cc/np.linalg.norm(Cc,axis=1,keepdims=True)
for j in range(16):
    q=H@H[j]; q[j]=-2
    print(j,[(int(k),round(float(q[k]),3)) for k in np.argsort(-q)[:4]])
# Additional input-channel directions are composed solely from incoming weight magnitudes.
w1=z['conv1_w']; w2=z['conv2_w']; S2=w2.sum((2,3)); S3=z['conv3_w'].sum((2,3))
n1=np.linalg.norm(w1.reshape(32,-1),axis=1)
dc1=np.linalg.norm(w1.sum((2,3)),axis=1)
energy2=np.sqrt(np.einsum('oihw,i->o',w2*w2,n1*n1))
dcenergy2=np.sqrt(np.einsum('oihw,i->o',w2*w2,dc1*dc1))
dirs={'weighted_norm':energy2,'dc_weighted_norm':dcenergy2}
for name,d in dirs.items(): dirs[name]=d/d.mean()
maps=np.load('/work/weight_maps.npz')
V=z['conv3_w'].reshape(96,-1)
for name in ['positive','soft']:
    B=maps[name]
    N=np.ones((96,1))
    Q=np.linalg.qr(N)[0]
    Bt=B-B@Q@Q.T
    u,s,vt=np.linalg.svd(Bt,full_matrices=False)
    for dn,d in dirs.items():
      print("\n",name,dn)
      for mu in [.1,.2,.3,.4,.6]:
        r=z['conv3_b']+mu*(S3@d);r-=r.mean()
        coef=(u*(s/(s*s+.03*s[0]**2)))@vt@r
        print(mu,np.round(coef,3),"lowest",np.argsort(coef)[:6])
# A weights-only regression shows how much of the row-sum vector is explained by the folded biases.
r=V.sum(1)
N=np.column_stack([np.ones(96),z['conv3_b'],np.linalg.norm(V,axis=1)])
coef=np.linalg.lstsq(N,r,rcond=None)[0]
print("\nrow-sum nuisance regression coefficients",coef,
      "explained fraction",1-np.sum((r-N@coef)**2)/np.sum((r-r.mean())**2))
