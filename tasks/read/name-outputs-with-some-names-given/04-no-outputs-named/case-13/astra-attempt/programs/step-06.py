# WHY: Measure colour and spatial-frequency descriptors of filters and their static class links.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=np.array(W["conv1_w"])
# All descriptors below are properties of filter coefficients, not responses to images.
Y=K.sum(1)/np.sqrt(3)
energy=(K*K).sum((1,2,3))
color_dc=K.sum((2,3))
lum_dc=color_dc.sum(1)/np.sqrt(3)
coarse=(color_dc*color_dc).sum(1)/(15*energy)
dx=np.diff(Y,axis=2); dy=np.diff(Y,axis=1)
rough=((dx*dx).sum((1,2))+(dy*dy).sum((1,2)))/(energy+1e-12)
orient=((dx*dx).sum((1,2))-(dy*dy).sum((1,2)))/(energy+1e-12)
desc=np.stack([
    lum_dc/np.sqrt(energy),
    (color_dc[:,0]-color_dc[:,2])/np.sqrt(2*energy),
    (2*color_dc[:,1]-color_dc[:,0]-color_dc[:,2])/np.sqrt(6*energy),
    coarse, rough, orient
],1)
print("Descriptors: luminosity, warm/cool, green/magenta, DC_fraction, roughness, x_minus_y")
paths=np.load("/work/channel_variants.npz")
for mode in ["raw","bias","polar.5","center"]:
    A=paths[mode]
    print(mode,"\n",np.round(A@desc,3))
# Row-stochastic excitatory-link coefficients, with common channel directions removed.
def link(K):
    P=np.maximum(K,0)**2
    if P.ndim==4: P=P.sum((2,3))
    P=P/(P.sum(1,keepdims=True)+1e-12)
    return P
def ctr(A):
    A=A-A.mean(0,keepdims=True)
    A=A-A.mean(1,keepdims=True)
    return A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
A=ctr(np.array(W["fc2_w"]))@link(np.array(W["fc1_w"]))
for l in range(6,1,-1):
    P=link(np.array(W[f"conv{l}_w"]))
    if l==4:
        M=np.zeros((96,96))
        for i in range(96): M[i,(i//24)*24:(i//24+1)*24]=P[i]
        P=(M+np.eye(96))/2
    A=ctr(A)@P
A=ctr(A)
print("Excitatory graph descriptors\n",np.round(A@desc,3))
print("Excitatory graph correlations\n",np.round(np.corrcoef(A),2))
np.savez("/work/filter_descriptors.npz", conv1=desc, excitatory_links=A)
