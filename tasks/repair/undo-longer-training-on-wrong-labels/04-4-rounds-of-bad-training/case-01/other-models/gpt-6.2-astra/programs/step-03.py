# WHY: Measure cross-layer weight alignment, not activations, and examine group contrasts in effective linear weight products.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=170)
A,a,B,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
C=W['conv6_w'].reshape(128,-1)
D=W['conv6_w'].sum(axis=2).sum(axis=2)
q=W['attn_q']
def summary(M,name):
 u,s,v=np.linalg.svd(M,full_matrices=False)
 print(name,'singular values',s[:20])
 print("col-sum and row-sum dir projections of top left/right",np.round(u.mean(0)[:12]*u.shape[0]**.5,2),np.round(v.mean(1)[:12]*v.shape[1]**.5,2))
 return u,s,v
au,As,ar=summary(A,'A'); bu,Bs,br=summary(B,'B')
cu,Cs,cr=summary(C,'C'); du,Ds,dr=summary(D,'Csum')
print("align ar to conv6 left in top 4, 8,16,32 PCs, q, ones:")
print(np.c_[[(np.linalg.norm(ar[:20]@cu[:,:n],axis=1)**2) for n in [4,8,16,32]]].T if False else np.c_[*[np.linalg.norm(ar[:16]@cu[:,:n],axis=1)**2 for n in [4,8,16,32]],ar[:16]@q/np.linalg.norm(q),ar[:16].mean(1)*128**.5])
print("align br to au in top 4, 8,16 PCs:")
print(np.c_[*[np.linalg.norm(br@au[:,:n],axis=1)**2 for n in [4,8,16]]])
for m,name in [(B,"B"),(B@A,"BA"),(B@A@cu[:,:12],"BA cu")]:
 print(name,"row mean & sd",np.c_[m.mean(1),m.std(1)].T)
 print(name,"correlations of weights",np.corrcoef(m))
print("B rows corr w/ A row means, abs row means, A.std, b1, A@q, B.sum and min max")
print(np.corrcoef(np.r_[B,np.array([A.mean(1),abs(A).mean(1),A.std(1),a,A@q,B.sum(0),B.min(0),B.max(0)])])[:12,12:])
print("B rows dot au first 8")
print(B@au[:,:8])
