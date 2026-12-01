# WHY: Measure weights-only effects of padding and of preserving composed conv1/conv2 kernels.
import numpy as np
from scipy.linalg import solve
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]; v=D["conv2_w"]
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx=np.flatnonzero(abs(pos[:,1])<=1); tar=pos[idx]
N=256
f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij")
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
ws=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
alphas=[2.4,3.0,3.0]
color=np.array([2.75,.20,.05])
R=[]; offsets=[]
for dy in range(-4,5):
    for dx in range(-2,3):
        a=v[:,:,max(0,dy):min(5,5+dy),max(0,dx):min(3,3+dx)]
        b=v[:,:,max(0,-dy):min(5,5-dy),max(0,-dx):min(3,3-dx)]
        R.append(np.einsum("oiyx,ojyx->ij",a,b))
        offsets.append([dy,dx])
R=np.array(R); offsets=np.array(offsets)
gain=np.sum(v*v,axis=(0,2,3))
mask=np.array([((pos[:,0]+y>=0)&(pos[:,0]+y<64)&
                (pos[:,1]+x>=0)&(pos[:,1]+x<64))
               for y in range(0,64,2) for x in range(0,64,2)],float)
MM=mask.T@mask/len(mask)
L=np.zeros((32,32*9))
for i in range(32): L[i,i*9:(i+1)*9]=1
wp=[]; wc=[]; wb=[]; Cs=[]; As=[]; qs=[]; Hs=[]; bs=[]
for c,alpha in enumerate(alphas):
    S=(fx*fx+fy*fy+(1/64)**2)**(-alpha/2)*(np.sinc(fx)*np.sinc(fy))**2
    cov=np.fft.ifft2(S).real; cov/=cov[0,0]
    dif=pos[:,None,:]-pos[None,:,:]
    C=cov[dif[:,:,0]%N,dif[:,:,1]%N]
    A=C[np.ix_(idx,idx)]
    q=np.linalg.solve(A,np.ones(9)); q/=q.sum()
    P=np.linalg.solve(A,C[idx,:]).T
    P+=(1-P.sum(axis=1))[:,None]*q
    base=ws[:,c]@P
    Cs.append(C); As.append(A); qs.append(q); wp.append(base)
    Cb=C*MM
    Ab=Cb[np.ix_(idx,idx)]
    qb=np.linalg.solve(Ab,np.ones(9)); qb/=qb.sum()
    Pb=np.linalg.solve(Ab,Cb[idx,:]).T
    Pb+=(1-Pb.sum(axis=1))[:,None]*qb
    wb.append(ws[:,c]@Pb)
    dif2=2*offsets[:,None,None,:]+tar[None,:,None,:]-pos[None,None,:,:]
    corr=cov[dif2[:,:,:,0]%N,dif2[:,:,:,1]%N]
    Hts=np.einsum("dij,dab->iajb",R,corr).reshape(32*9,32*15)
    Htt=Hts.reshape(32,9,32,15)[:,:,:,idx].reshape(288,288)
    direct=np.einsum("ij,ab->iajb",np.diag(gain),C[idx,:]).reshape(288,480)
    # Equal weighting of direct and composed kernel errors.
    B=(Hts+direct)/2
    H=B.reshape(32,9,32,15)[:,:,:,idx].reshape(288,288)
    H=(H+H.T)/2
    rhs=B@ws[:,c].reshape(-1)
    HiL=solve(H,L.T,assume_a="pos")
    raw=solve(H,rhs,assume_a="pos")
    delta=solve(L@HiL,ws[:,c].sum(axis=1)-L@raw,assume_a="pos")
    sol=(raw+HiL@delta).reshape(32,9)
    wc.append(sol); Hs.append(H); bs.append(rhs)
wp=np.stack(wp,axis=1); wc=np.stack(wc,axis=1); wb=np.stack(wb,axis=1)
Cs=np.array(Cs); As=np.array(As); qs=np.array(qs)
def energies(a,Cs):
    return np.einsum("oci,cij,ocj,c->o",a,Cs,a,color)
source_energy=energies(ws,Cs)
def diagnostics(label,target):
    emb=np.zeros_like(ws); emb[:,:,idx]=target
    e=ws-emb
    print(label)
    print("Per-filter spectral error/source energy:",np.round(energies(e,Cs)/source_energy,3))
    print("Energy ratios:",np.round(energies(target,As)/source_energy,3))
    print("Total spectral error:",energies(e,Cs).sum()/source_energy.sum())
    print("Padding-averaged error:",energies(e,Cs*MM).sum()/energies(ws,Cs*MM).sum())
    vals=[]
    for c in range(3):
        t=target[:,c].ravel()
        vals.append(color[c]*(t@Hs[c]@t-2*t@bs[c]))
    print("Combined kernel objective (common constant omitted):",sum(vals))
diagnostics("Direct projection",wp)
diagnostics("Composition-aware projection",wc)
diagnostics("Padding-aware projection",wb)
print("Composition correction relative kernel energy:",
      np.round(energies(wc-wp,As)/source_energy,4))
print("Padding correction relative kernel energy:",
      np.round(energies(wb-wp,As)/source_energy,4))
np.savez("/work/projection_analysis.npz",ws=ws,wp=wp,wc=wc,wb=wb,Cs=Cs,As=As,
         qs=qs,Q=Q,color=color,Hs=np.array(Hs),bs=np.array(bs),idx=idx,MM=MM)
