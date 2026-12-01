# WHY: Analyze Fourier geometry of learned filters and truncated weight products only.
# No input, output, or hidden activation is computed by this block.
import numpy as np
z=np.load("/work/source_weights.npz")
C={i:z[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=C[4][g*24:(g+1)*24]
F=z["conv1_w"]
color=F.sum((2,3))
L=F.sum(1)
spec=abs(np.fft.fft2(L,s=(32,32)))**2
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.hypot(fx,fy)
regions={
    "coarse_vertical":(abs(fx)>2*abs(fy))&(rad>.04)&(rad<.25),
    "coarse_horizontal":(abs(fy)>2*abs(fx))&(rad>.04)&(rad<.25),
    "fine":rad>.35,
}
attrs={k:np.sqrt(spec[:,mask].mean(1)) for k,mask in regions.items()}
attrs["warm_DC"]=color[:,0]-color[:,2]
attrs["luminance_DC"]=color.sum(1)
def trunc(M,k):
    u,s,v=np.linalg.svd(M,full_matrices=False)
    n=min(k,len(s))
    return (u[:,:n]*s[:n])@v[:n]
for rank in [8,16,32,128]:
    A=z["fc2_w"]@trunc(z["fc1_w"],rank)
    for B in [C[6],C[5],np.eye(96)+R,C[3],C[2]]:
        A=A@trunc(B,rank)
    for a,b in [(0,5),(7,2)]:
        d=A[a]-A[b]; d/=np.linalg.norm(d)
        vals={name:float(d@v/np.linalg.norm(v)) for name,v in attrs.items()}
        print("rank",rank,"contrast",f"{a}-{b}",{k:round(v,3) for k,v in vals.items()})
