# WHY: Compose convolution coefficients and use their energies as weight-derived priors; no input is evaluated.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz"); G=np.load("/work/weight_diagnostics.npz")
E=np.zeros((64,3,11,9))
for u in range(5):
    for v in range(3):
        piece=np.einsum("oi,ichw->ochw",W["conv2_w"][:,:,u,v],W["conv1_w"])
        E[:,:,2*u:2*u+3,2*v:2*v+5]+=piece
K3=W["conv3_w"].sum((2,3))
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
b=W["conv3_b"]
D=G["F"]@W["conv6_w"].sum((2,3))@W["conv5_w"].sum((2,3))@(np.eye(96)+.5*G["K4"])
D/=np.linalg.norm(D,axis=1,keepdims=True)
F=np.fft.rfft2(E,s=(32,32))
fy=np.fft.fftfreq(32)[:,None];fx=np.fft.rfftfreq(32)[None,:]
radius=np.sqrt(fx**2+fy**2)
for exponent in [0.,1.,2.,3.]:
    spectral=(radius+.04)**(-exponent)
    energy=np.sqrt((np.abs(F)**2*spectral).sum((1,2,3)))
    energy/=energy.mean()
    print("\nFilter energy exponent",exponent,"relative range",np.round([energy.min(),energy.max()],3))
    for prior in [.1,.2,.3,.4]:
        direction=energy*prior
        # This is a bias/coefficient contraction, not a hidden activation for an image.
        residual=b+K3@direction
        score=D@(residual/rn)
        print("prior",prior,"scores",np.round(score,3),"lowest",np.argsort(score)[:6])
    for reg in [1.,10.]:
        M=K3/rn[:,None]
        v=lsq_linear(np.vstack([M,np.sqrt(reg)*np.diag(1/energy)]),
                     np.r_[-b/rn,np.full(64,.3*np.sqrt(reg))],bounds=(0,1.5)).x
        score=D@((b+K3@v)/rn)
        print("fitted weight-prior reg",reg,"scores",np.round(score,3),"lowest",np.argsort(score)[:6])
np.save("/work/conv12_composed_coefficients.npy",E)
