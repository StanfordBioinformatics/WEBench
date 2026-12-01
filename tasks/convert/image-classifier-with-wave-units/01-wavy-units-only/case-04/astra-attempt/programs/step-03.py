# WHY: Construct weights from a Fourier-series identity for ReLU; check only scalar equations, not network behavior.
import numpy as np
S=np.load("/work/source_packet.npz")
M=15
n=2*np.arange(M,dtype=np.float64)+1
E=0.25-2/np.pi**2*np.sum(1/n**2)
alpha=0.5

def make_block(radii):
    C=len(radii)
    a=np.zeros((C,16),dtype=np.float64)
    t=np.zeros_like(a)
    c=np.zeros_like(a)
    d=np.zeros(C,dtype=np.float64)
    for k,R in enumerate(radii):
        freq=n*np.pi/(2*R)
        K=2*R/(np.pi**2*n**2) + alpha*(R*E)/M
        a[k,:14]=freq[:14]
        c[k,:14]=2*K[:14]
        slope=np.dot(a[k,:14],c[k,:14])
        a[k,14:]=freq[-1]
        t[k,15]=np.pi/2
        total=(0.5-slope)/freq[-1]
        difference=2*K[-1]
        c[k,14]=(total+difference)/2
        c[k,15]=(total-difference)/2
        d[k]=R/4-np.dot(c[k],t[k]+0.5)
    return a,t,c,d

out={k:S["source_"+k].astype(np.float64).copy() for k in ["w1","b1","w2","b2","head","bias"]}
radii=[]
for layer in (1,2):
    R=1.5*S[f"probe_abs_pre{layer}"]
    radii.append(R)
    block=make_block(R)
    for key,value in zip(["a","t","c","d"],block):
        out[f"{key}{layer}"]=value
np.savez("/work/answer.npz",**out)
np.savez("/work/design.npz",R1=radii[0],R2=radii[1],n=n,alpha=np.array(alpha),tail=np.array(E))

# Scalar Fourier analysis on the normalized interval, not a network execution.
u=np.linspace(-1,1,200001)
g=0.5*u+0.25-np.cos(np.pi*u[:,None]*n)@(2/(np.pi**2*n**2)+alpha*E/M)
err=g-np.maximum(u,0)
print("Normalized scalar maximum absolute error (dense grid):",np.max(np.abs(err)))
print("Normalized scalar RMS error (uniform grid):",np.sqrt(np.mean(err**2)))
print("Normalized value at the kink:",(1-alpha)*E)
# Verify the algebraic Snake representation of that scalar equation.
a,t,c,d=make_block(np.array([1.0]))
v=a[0]*u[::200,None]+t[0]
snake=(v+np.sin(v)**2)@c[0]+d[0]
print("Snake / Fourier algebra discrepancy:",np.max(np.abs(snake-g[::200])))
print("Layer 1 radii:",radii[0])
print("Layer 2 radii:",radii[1])
print("Saved float64 parameters:",sum(v.size for v in out.values()))
