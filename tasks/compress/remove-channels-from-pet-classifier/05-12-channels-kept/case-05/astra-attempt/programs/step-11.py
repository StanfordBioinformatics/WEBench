# WHY: Derive a deeper weight-composition metric and a conservative fc2-aware output metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,128,7)
A=D["A"];B=D["B"]
s4=np.asarray(W["bn4_gamma"])/np.sqrt(np.asarray(W["bn4_var"])+1e-5)
L4=np.zeros((96,96,3,3))
for g in range(4):
    L4[g*24:(g+1)*24,g*24:(g+1)*24]=np.asarray(W["conv4_w"])[g*24:(g+1)*24]*s4[g*24:(g+1)*24,None,None,None]
L4[:,:,1,1]+=np.eye(96)
L5=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,96,7)
L5=L5*(W["bn5_gamma"]/np.sqrt(W["bn5_var"]+1e-5))[:,None,None]
J=np.zeros((128,96,3,9))
for y in range(3):
    for x4 in range(3):
        for x5 in range(7):
            J[:,:,y,x4+x5]+=L5[:,:,x5]@L4[:,:,y,x4]
lag=[]
for d in range(3):
    C=np.zeros((128,128))
    for y in range(3-d):
        for x in range(9):
            C+=J[:,:,y,x]@J[:,:,y+d,x].T
    lag.append(C)
scale=np.trace(lag[0])/128
lag=[c/scale for c in lag]
G5=np.load("/work/metrics.npz")["G5"]
G5=G5/(np.trace(G5)/128)
Cfield=np.zeros((8*128,8*128))
for y in range(8):
    for z in range(8):
        if abs(z-y)<=2:
            C=lag[abs(z-y)] if z>=y else lag[abs(z-y)].T
            Cfield[y*128:(y+1)*128,z*128:(z+1)*128]=C
print("composed vertical covariance eigenvalues",np.linalg.eigvalsh(Cfield)[[0,-1]])
L=np.zeros((8,128,8,128))
for p in range(8):
    for r in range(7):
        t=p+r-3
        if 0<=t<8:L[p,:,t,:]=F[:,:,r]
L=L.reshape(8,128,1024)
Gs=np.array([[L[p]@Cfield@L[q].T for q in range(8)] for p in range(8)])
Gl=sum(Gs[p,p] for p in range(8))/8
Gp=Gs.mean(axis=(0,1))
Q=A.T@A;Q/=np.sqrt(np.diag(Q)[:,None]*np.diag(Q)[None,:])
mask=~np.eye(128,dtype=bool)
for name,G in [("conv4+5 local",Gl),("conv4+5 pooled",Gp)]:
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    vals=np.linalg.eigvalsh(A@G@A.T)[::-1]
    print(name,"alignment",np.corrcoef(C[mask],Q[mask])[0,1],
          "rank12 energy",np.sum(vals[:12])/np.sum(vals))
Mout=.5*(B.T@B)+.5*np.diag(np.sum(B*B,axis=0))
ev,V=np.linalg.eigh(Mout)
sqrtout=(V*np.sqrt(ev))@V.T
invout=(V/np.sqrt(ev))@V.T
print("output metric eigenvalue range",ev[0],ev[-1])
np.savez("/work/deeper_metric.npz",Gs=Gs,Cfield=Cfield,sqrtout=sqrtout,invout=invout)
