# WHY: Examine pairwise moment estimates and weight geometry, without computing network activations or outputs.
import numpy as np
S=np.load('/work/source_arrays.npz')
C=np.linalg.inv(S['P']) @ np.linalg.inv(S['P']).T
X=S['deploy_x']; D=np.cov(X,rowvar=False,bias=True); m=X.mean(0)
pairs=S['planes'].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.zeros((12,12))
for b,ix in enumerate(pairs):
    c=C[np.ix_(ix,ix)]; d=D[np.ix_(ix,ix)]
    ec,vc=np.linalg.eigh(c); ed,vd=np.linalg.eigh(d)
    ac=np.arctan2(vc[1,-1],vc[0,-1])
    ad=np.arctan2(vd[1,-1],vd[0,-1])
    t=(ad-ac+np.pi/2)%np.pi-np.pi/2
    r=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    g=np.sqrt(np.trace(np.linalg.solve(c,r.T@d@r))/2)
    A[np.ix_(ix,ix)]=g*r
    print(b,ix,"source eig",ec,"deploy eig",ed,"angle(deg)",np.degrees(t),"g",g,
          "trace gain",np.sqrt(np.trace(d)/np.trace(c)))
print("raw beta",m-A@S['mu'])
for k in ['W1','W2','W3']:
    print(k,"sv",np.linalg.svd(S[k],compute_uv=False))
V=S['W1']@S['P']
G=V.T@V
H=(S['W3']@S['W2']@V)
print("linear product singular values",np.linalg.svd(H,compute_uv=False))
for b,ix in enumerate(pairs):
    print("pair",b,"first-layer variance energy",np.trace(G[np.ix_(ix,ix)]@C[np.ix_(ix,ix)]),
          "product variance energy",np.trace((H[:,ix].T@H[:,ix])@C[np.ix_(ix,ix)]))
np.savez('/work/moments.npz', C=C, D=D, mean=m, pairs=pairs, A_raw=A)
