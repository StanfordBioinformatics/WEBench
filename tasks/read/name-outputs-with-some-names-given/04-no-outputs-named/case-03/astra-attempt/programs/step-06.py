# WHY: Compute spectral invariants of weight products and relate them to output-weight directions.
import numpy as np
D=np.load("/work/weights.npz")
F=D["fc2_w"]-D["fc2_w"].mean(0)
A={}
for i in range(2,7):
    w=D[f"conv{i}_w"]
    a=w.sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t+np.eye(96)
    A[i]=a
coef={6:F@D["fc1_w"]}
for i in range(6,1,-1):coef[i-1]=coef[i]@A[i]
n=24
freq=np.fft.fftfreq(n)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
rad=np.sqrt(fy**2+fx**2).reshape(-1)
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float).T
basis/=np.linalg.norm(basis,axis=0)
spec={}
T=None
for i,scale,dil in [(1,1,1),(2,2,1),(3,4,2),(4,8,1)]:
    w=D[f"conv{i}_w"]
    ky,kx=np.meshgrid(np.arange(w.shape[2]),np.arange(w.shape[3]),indexing="ij")
    phase=np.exp(2j*np.pi*scale*dil*(fy.reshape(-1,1,1)*ky+fx.reshape(-1,1,1)*kx))
    H=np.einsum("oiyx,fyx->foi",w,phase,optimize=True)
    if i==4:
        Hfull=np.zeros((n*n,96,96),complex)
        for g in range(4):Hfull[:,g*24:(g+1)*24,g*24:(g+1)*24]=H[:,g*24:(g+1)*24]
        H=Hfull+np.eye(96)[None]
    T=H if T is None else H@T
    P=np.abs(T@basis)**2
    # Per-channel filter-energy descriptors, independent of any input.
    total=P.sum((0,2))+1e-30
    desc=np.column_stack([
        P[rad<.12,:,0].sum(0)/total,
        P[(rad>=.12)&(rad<.3),:,0].sum(0)/total,
        P[rad>=.3,:,0].sum(0)/total,
        P[:,:,1].sum(0)/total,
        P[:,:,2].sum(0)/total,
        np.sqrt(total)
    ])
    z=coef[i]@desc
    z=(z-z.mean(0))/(z.std(0)+1e-20)
    print("layer",i,"columns: low,mid,high luma; red-blue,green opponent; total norm")
    print(np.round(z,2))
    # Class-weighted spectral-norm bins retain magnitudes rather than ratios.
    norms=np.sqrt(P[:,:,0]+1e-30)
    b=np.column_stack([norms[rad<.12].mean(0),
                       norms[(rad>=.12)&(rad<.3)].mean(0),
                       norms[rad>=.3].mean(0)])
    z=coef[i]@b
    z=(z-z.mean(0))/(z.std(0)+1e-20)
    print("weighted spectral norm low/mid/high\n",np.round(z,2))
    spec[f"desc{i}"]=desc
    spec[f"coeff{i}"]=coef[i]
np.savez("/work/spectral.npz",**spec)
