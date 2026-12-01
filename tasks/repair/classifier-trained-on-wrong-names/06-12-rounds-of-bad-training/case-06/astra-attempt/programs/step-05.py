# WHY: Measure cross-layer spectral alignment and class-contrast geometry from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
u,s,vt=np.linalg.svd(A,full_matrices=False)
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
print("conv6 singular values",sc)
print("A right vs conv6 left top12 squared overlaps")
print((vt[:12]@uc[:,:12])**2)
print("conv6 top12 column norms through A",np.linalg.norm(A@uc[:,:12],axis=0))
print("conv6 top12 overlaps constant and bias")
print(np.c_[uc[:,:12].T@np.ones(128)/np.sqrt(128),uc[:,:12].T@np.asarray(W["conv6_b"])/np.linalg.norm(W["conv6_b"])])
groups=[[0,1,3,6],[8,2,7,10],[9,4,5,11]]
# Orthonormal label-space decomposition: group contrasts, three retained-vs-suppressed contrasts, six suppressed-only contrasts.
G=np.zeros((3,12)); S=np.zeros((3,12)); D=np.zeros((6,12))
for k,g in enumerate(groups):
    G[k,g]=.5
    S[k,g[0]]=np.sqrt(3)/2; S[k,g[1:]]=-1/(2*np.sqrt(3))
    D[2*k,g[1:]]=[1/np.sqrt(2),-1/np.sqrt(2),0]
    D[2*k+1,g[1:]]=[1/np.sqrt(6),1/np.sqrt(6),-2/np.sqrt(6)]
H=np.array([[1,-1,0],[1,1,-2]],float); H/=np.linalg.norm(H,axis=1)[:,None]
L=np.r_[H@G,S,D]
print("contrast names G1,G2,S0,S8,S9,D01,D02,D81,D82,D91,D92")
print("contrast B norms",np.linalg.norm(L@B,axis=1))
print("contrast BA norms",np.linalg.norm(L@B@A,axis=1))
print("contrast B Aleft-top10 norms",np.linalg.norm(L@B@u[:,:10],axis=1))
print("contrast Gram projected A top10")
print((L@B@u[:,:10])@(L@B@u[:,:10]).T)
print("contrast B row sums",L@B@np.ones(128))
np.savez("/work/weight_geometry.npz",L=L,G=G,S=S,D=D,uc=uc,sc=sc,u=u,s=s,vt=vt)
