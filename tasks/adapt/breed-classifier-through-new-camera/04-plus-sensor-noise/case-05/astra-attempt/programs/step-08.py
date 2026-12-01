# WHY: Test a richer covariance regularizer by balancing quadratic norms of stored first-layer weight tensors only.
import numpy as np
z=np.load("/work/source_arrays.npz")
N=192
w=2*np.pi*np.fft.fftfreq(N)
L=4*np.sin(w[:,None]/2)**2+4*np.sin(w[None,:]/2)**2
yy,xx=np.meshgrid(w,w,indexing="ij")
ph=np.exp(1j*(yy[...,None,None]*np.arange(-1,2)[None,None,:,None]+xx[...,None,None]*np.arange(-2,3)[None,None,None,:]))
F=np.einsum("ochw,ijhw->ijoc",z["conv1_w"],ph,optimize=True)
pairs=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
features=np.stack([np.real(F[...,a]*F[...,b].conj())*(1 if a==b else 2)
                   for a,b in pairs],axis=-1)
rows=[]
for beta in np.arange(2.2,3.21,.1):
    for aa in [0,.125,.25,.375,.5,.75]:
        S=(.05**2+L)**(-beta/2)*np.exp(-aa*L);S/=S.mean()
        V=np.einsum("ij,ijok->ok",S,features,optimize=True)/(N*N)
        coeff=np.linalg.lstsq(V,np.ones(32),rcond=None)[0]
        C=np.zeros((3,3))
        for t,(a,b) in zip(coeff,pairs):
            C[a,b]=C[b,a]=t
        eig=np.linalg.eigvalsh(C)
        if eig[0]>0:
            residual=V@coeff-1
            rows.append((float(np.mean(residual**2)),float(beta),aa,C))
rows.sort(key=lambda r:r[0])
for err,beta,aa,C in rows[:6]:
    print("norm residual / exponent / antialias",err,beta,aa)
    print("covariance:\n",C)
    print("eigenvalues",np.linalg.eigvalsh(C))
np.savez("/work/richer_weight_prior.npz",
         residual=rows[0][0],beta=rows[0][1],antialias=rows[0][2],C=rows[0][3])
# DC discrepancy decomposed into luminance and two chromatic directions.
op=np.load("/work/operator_grams.npz")
T=op["T"]; D=z["conv1_w"].sum(axis=(2,3))
basis=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float).T
basis/=np.linalg.norm(basis,axis=0)
for name in ["inverse_nl0_dc0","inverse_nl1_dc0"]:
    cand=np.load("/work/"+name+".npz")
    E=cand["conv1_w"].sum(axis=(2,3))@T-D
    print(name,"DC relative discrepancies along luma/RG/BY:",
          np.linalg.norm(E@basis,axis=0)/np.linalg.norm(D@basis,axis=0))
