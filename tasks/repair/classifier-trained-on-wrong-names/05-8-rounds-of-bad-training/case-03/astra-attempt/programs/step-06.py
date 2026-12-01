# WHY: Inspect class-selectivity and first-layer geometry of suspected suppressor units, using weights only.
import numpy as np
D=np.load('/work/supplied.npz')
N=np.load('/work/nuisance_geometry.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
G=np.array([[0,1,3,6],[2,7,8,10],[5,9,11,4]])
L=G[:,:3].ravel(); K=G[:,-1]
s=N['nuisance']; out=N['outliers']
u=s/np.linalg.norm(s)
v=u@A
d=B[K].mean(0)-B[L].mean(0)
sx=np.r_[s,d[-1]]; ux=sx/np.linalg.norm(sx)
C=B-B.mean(0)
C=C-np.outer(C@ux,ux)
std=C[:,:128].std(0)
order=np.argsort(std)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("least selective columns: index, fc2 centered std, fc1 rowmean, fc1 rownorm, fc1 bias, nuisance loading")
for j in order[:30]:
    print(j,np.round([std[j],A[j,:128].mean(),np.linalg.norm(A[j,:128]),A[j,-1],s[j]],5))
print("extreme columns",out)
print("their fc1 rowmeans",A[out,:128].mean(1),"fc2 centered std",std[out])
print("nuisance first-layer image quantiles",np.quantile(v[:128],[0,.1,.25,.5,.75,.9,1]))
print("image spatial mean",v[:128].mean(),"spatial sd",v[:128].std(),"bias",v[-1],
      "positive fraction",np.mean(v[:128]>0))
for n in [8,12,16,24]:
    controls=np.array([j for j in order if j not in out])[:n]
    target=A[controls,:128].mean()
    initial=A[out,:128].mean()
    decrement=np.mean(u[out])*v[:128].mean()
    ratio=(initial-target)/decrement
    print("controls",n,"mean",target,"matching projection fraction",ratio)
print("fc1 rowmean average under partial projection")
for alpha in [0,.5,.65,.8,1]:
    C1=A-alpha*np.outer(u,v)
    print(alpha,"global",C1[:,:128].mean(),"extreme means",C1[out,:128].mean(1))
