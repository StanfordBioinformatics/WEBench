# WHY: Measure spatial-frequency energy of weight templates and anchor contrasts in head-weight geometry.
# These are statistics of weights only; no inputs, activations, or EXECUTE results are involved.
import numpy as np
from scipy.spatial.distance import cdist
T=np.load("/work/spatial_weight_templates.npz")
for name in T.files:
    K=T[name]
    H,V=K.shape[-2:]
    fy=np.fft.fftfreq(H)[:,None]
    fx=np.fft.rfftfreq(V)[None,:]
    r=np.sqrt(fy*fy+fx*fx)
    lum=K.mean(1)
    P=np.abs(np.fft.rfft2(lum))**2
    mult=np.ones(P.shape[-1]); mult[1:]=2
    P*=mult
    total=P.sum((1,2))
    stats=np.column_stack([(P*r).sum((1,2))/total]+
                          [P[:,r>t].sum(1)/total for t in [.05,.1,.2,.3]])
    print("\n",name,"luma spectrum: mean frequency, fraction above .05,.1,.2,.3")
    print(np.round(stats,4))
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
P=np.load("/work/products.npz")
embeddings={"head":F,"fc1_product":F@A,
            "through_conv6":P["product_to_conv6_input"],
            "through_conv5":P["product_to_conv5_input"]}
for name,E in embeddings.items():
    E=E/np.linalg.norm(E,axis=1)[:,None]
    C=E@E.T
    # Two coat-related analogies, each with unavoidable differences in other attributes.
    contrasts=np.column_stack([C[:,2]-C[:,0], C[:,10]-C[:,5],
                               C[:,5],C[:,4],C[:,10]])
    print("\n",name,"columns Pom-Shiba, Havanese-PitBull, PitBull, StBernard, Havanese")
    print(np.round(contrasts,4))
