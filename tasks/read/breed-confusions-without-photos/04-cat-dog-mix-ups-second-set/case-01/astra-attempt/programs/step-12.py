# WHY: Inspect and denoise weight products spectrally; this does not use activations or behavioral samples.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
v=W["fc2_w"]-W["fc2_w"].mean(axis=0,keepdims=True)
U,s,Vt=np.linalg.svd(W["fc1_w"],full_matrices=False)
print("fc1 singular values:",s)
print("fc2 energy on fc1 left singular components:",np.sum((v@U)**2,axis=0)[:32])
print("Head / attention-query alignment:",(v@W["fc1_w"])@W["attn_q"])
saved={}
for rank in [4,8,12,16,32,64,128]:
    z=(v@U[:,:rank]*s[:rank])@Vt[:rank]
    G=z@z.T
    C=G/np.outer(np.sqrt(np.diag(G)),np.sqrt(np.diag(G)))
    print("rank",rank,"cosine")
    print(C)
    saved[str(rank)]=z
np.savez("/work/spectral_heads.npz",**saved)
print("fc1 row norms range:",np.min(np.linalg.norm(W["fc1_w"],axis=1)),np.max(np.linalg.norm(W["fc1_w"],axis=1)))
