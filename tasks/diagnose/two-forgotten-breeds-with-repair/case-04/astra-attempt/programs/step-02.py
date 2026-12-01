# WHY: Measure class-direction strength and adjacent-layer consistency using weights only.
import numpy as np
z=np.load('/work/original.npz')
F=z['fc2_w']; A=z['fc1_w']; V=z['conv6_w'][:,:,:,0]; U=z['conv5_w'][:,:,0,:]
Fc=F-F.mean(0)
B=Fc@A
C=V.sum(2)
D=U.sum(2)
T=B@C
K=np.einsum('co,oik->cik',B,V)
P=T@D
Un=U.reshape(128,-1)
G5=Un@Un.T
G6=np.einsum('oik,ojk->ij',V,V)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("columns: j, head-norm, FcA-norm, FcAC-norm, FcACD-norm, projected conv5 variance, projected conv6 variance")
for j in range(12):
    t=T[j]/np.linalg.norm(T[j])
    print(j,*(round(x,5) for x in [np.linalg.norm(Fc[j]),np.linalg.norm(B[j]),np.linalg.norm(T[j]),np.linalg.norm(P[j]),t@G5@t,t@G6@t]))
print("Class dot products at conv5 output (normalised):")
print(T@T.T / np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("Class dot products after conv5 (normalised):")
print(P@P.T / np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
print("Class linear bias contributions from conv5, conv6, fc1:")
print(np.c_[T@z['conv5_b'],B@z['conv6_b'],Fc@z['fc1_b'],z['fc2_b']])
print("Within-channel covariance alignment G5/G6:", np.corrcoef(G5.ravel(),G6.ravel())[0,1])
print("Diagonal norm corr:",np.corrcoef(np.diag(G5),np.diag(G6))[0,1])
print("b5, norm5, norm6, class dominant and margins:")
for i in range(128):
    if i%16==0: print("channels",i,"through",min(i+15,127))
    if i%16==0: print(np.c_[z['conv5_b'][i:i+16],np.sqrt(np.diag(G5)[i:i+16]),np.sqrt(np.diag(G6)[i:i+16]),np.argmax(T[:,i:i+16],axis=0),T[:,i:i+16].max(0)-T[:,i:i+16].min(0)].T)
np.savez('/work/weight_diag.npz',T=T,B=B,D=D,C=C,G5=G5,G6=G6)
