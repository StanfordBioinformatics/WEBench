# WHY: Recover exact linear transformations between source and repaired final-layer weight matrices.
import numpy as np
Z=np.load('/work/weight_heads.npz'); R=np.load('/work/reference_heads.npz')
A,B=Z['A'],Z['B']; HB=R['HB']
np.set_printoptions(precision=5,suppress=True,linewidth=190)
bw=B[:,:128]
targets=[4,6,11]; lost=[i for i in range(12) if i not in targets]
for j in [5,6]:
    Y=B+Z[f'D2_{j}']; yw=Y[:,:128]
    L=yw@np.linalg.pinv(bw)
    print("candidate",j,"linear residual",np.linalg.norm(yw-L@bw))
    print("left transform\n",L)
    print("left transform eigenvalues",np.linalg.eigvals(L))
    print("left transform singulars",np.linalg.svd(L,compute_uv=False))
    print("row-sum norm",np.linalg.norm(yw.sum(0)))
    print("lost/source-target cross Gram\n",yw[lost]@bw[targets].T)
    print("source target Gram\n",bw[targets]@bw[targets].T)
    print("target/source-target cross Gram\n",yw[targets]@bw[targets].T)
    print("bias residual against weight transform",Y[:,-1]-L@B[:,-1])
    print("source/repair cross-Gram asymmetry",np.linalg.norm(yw@bw.T-bw@yw.T))
print("rowwise ratio 5/6 final-layer delta")
for i in range(12):
    x=Z['D2_6'][i];y=Z['D2_5'][i]
    s=np.dot(x,y)/np.dot(x,x)
    print(i,s,np.linalg.norm(y-s*x))
# Compare projection-modified class-contrast Gram matrices to the recovered endpoint.
C=np.eye(12)-np.ones((12,12))/12
H=C@HB[:,:128]; Hgram=H@H.T
for j in [-1]+list(range(10)):
    Y=B if j<0 else B+Z[f'D2_{j}']
    Y=C@Y[:,:128]
    gram=Y@Y.T
    scale=np.sum(gram*Hgram)/np.sum(gram**2)
    print("contrast Gram",j,"best scale",scale,"relative residual",np.linalg.norm(scale*gram-Hgram)/np.linalg.norm(Hgram))
