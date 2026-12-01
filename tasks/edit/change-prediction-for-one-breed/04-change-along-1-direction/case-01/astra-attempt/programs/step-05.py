# WHY: Summarize EXECUTE measurements and fixed head geometry to inform an analytic edit.
import numpy as np
p=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
print("saved keys",p[0].files)
G=np.concatenate([a['source__features'] for a in p])
H=np.concatenate([a['source__hidden'] for a in p])
Z=np.concatenate([a['source__outputs'] for a in p])
np.savez('/work/measured.npz',G=G,H=H,Z=Z)
A=W['fc1_w']; B=W['fc2_w']; b=W['fc1_b']
for name,sl in [('target',slice(0,4)),('close',slice(4,12)),('unrelated',slice(12,36))]:
    g=G[sl]
    print(name,"predictions",Z[sl].argmax(1))
    print(name,"logits",np.round(Z[sl],2))
    print(name,"feature norms",np.round(np.linalg.norm(g,axis=1),2),
          "centroid norm",np.linalg.norm(g.mean(0)),
          "centered rms",np.sqrt(np.mean(np.sum((g-g.mean(0))**2,axis=1))))
print("target feature gram",np.round(G[:4]@G[:4].T,1))
print("mean cosine matrix")
M=np.array([G[:4].mean(0),G[4:12].mean(0),G[12:36].mean(0)])
print((M@M.T)/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)))
eligible=np.flatnonzero(B.argmax(0)==1)
for j in eligible:
    print("unit",j,"B",np.round(B[:,j],3),"bias",round(float(b[j]),3),
          "Hmeans",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:36,j].mean()],3),
          "Hmax",round(float(H[:,j].max()),3))
print("feature singular values",np.round(np.linalg.svd(G-G.mean(0),compute_uv=False),3))
