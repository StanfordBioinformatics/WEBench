# WHY: Measure spatial-frequency and color statistics of composed weight kernels, then contract them with class-weight directions.
# All quantities are derived from supplied weights; these are not responses to images.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K1=W["conv1_w"]
K2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        K2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,ichw->ochw",W["conv2_w"][:,:,y,x],K1,optimize=True)
K3=np.zeros((96,3,27,25))
for y in range(3):
    for x in range(3):
        K3[:,:,8*y:8*y+11,8*x:8*x+9]+=np.einsum("oi,ichw->ochw",W["conv3_w"][:,:,y,x],K2,optimize=True)
def descriptors(K):
    # Per-kernel descriptors, normalized so folded per-channel scales do not dominate.
    K=K/np.maximum(np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None,None,None],1e-15)
    dc=K.sum(axis=(2,3))
    L=K.sum(axis=1)/np.sqrt(3)
    ft=np.fft.fft2(L,s=(64,64))
    power=np.abs(ft)**2
    yy=np.fft.fftfreq(64)[:,None]
    xx=np.fft.fftfreq(64)[None,:]
    total=power.sum(axis=(1,2))
    fine=(power*((xx*xx+yy*yy)>.12)).sum(axis=(1,2))/np.maximum(total,1e-15)
    vertical=(power*xx**2).sum(axis=(1,2))/np.maximum(total,1e-15)
    horizontal=(power*yy**2).sum(axis=(1,2))/np.maximum(total,1e-15)
    chroma=((K[:,0]-K[:,2])**2).sum(axis=(1,2))
    return np.column_stack([dc.sum(axis=1),dc[:,0]-dc[:,2],fine,vertical-horizontal,chroma])
D=[descriptors(K1),descriptors(K2),descriptors(K3)]
names=["brightness_DC","warm_DC","fine_energy","vertical_minus_horizontal","red_blue_energy"]
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
for clip in [False,True]:
    z=F@W["fc1_w"]
    for n in [6,5,4,3,2]:
        if clip:z=np.maximum(z,0)
        m=W[f"conv{n}_w"].sum(axis=(2,3))
        if n==4:
            full=np.zeros((96,96))
            for g in range(4):
                full[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
            m=np.eye(96)+0.5*full
        z=z@m
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-15)
        if n in [4,3,2]:
            ell={4:3,3:2,2:1}[n]
            desc=z@D[ell-1]
            desc=(desc-desc.mean(axis=0))/np.maximum(desc.std(axis=0),1e-15)
            print("\nclip",clip,"early layer",ell,"columns",names)
            for u in range(12):print(u,desc[u])
