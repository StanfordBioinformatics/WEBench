# WHY: Recover original head-row positions by aligning trained weights with the identified initialization stream.
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=3,suppress=True,linewidth=180)

seed=int(np.load("/work/recovered_seed.npy")[0])
raw=np.random.RandomState(seed).randint(0,2**32,700000,dtype=np.uint32)
stream=(raw&0xffffff).astype(np.float64)/16777216.0-0.5
f=np.asarray(W["fc1_w"])
rows=np.array([14,46,55,57,61,62,63,65,80,102,104,108,120])
template=np.zeros_like(f)
template[rows]=f[rows]-f[rows].mean(axis=1,keepdims=True)
t=template.ravel()
nfft=next_fast_len(len(stream)+len(t)-1)
corr=irfft(rfft(stream,nfft)*rfft(t[::-1],nfft),nfft)[len(t)-1:len(stream)]
corr/=np.linalg.norm(t)*np.sqrt(len(rows)*128/12)
peaks=np.argsort(corr)[-10:][::-1]
print("fc1 initialization offsets and correlations:",[(int(i),float(corr[i])) for i in peaks])
off=int(peaks[0])
init1=stream[off:off+16384].reshape(128,128)*(2/np.sqrt(128))
print("Full fc1 cosine:",np.sum(init1*f)/(np.linalg.norm(init1)*np.linalg.norm(f)))
print("fc1 bias cosine:",
      np.corrcoef(stream[off+16384:off+16512],W["fc1_b"])[0,1])

for extra in [0,1,128,129]:
    off2=off+16512+extra
    init2=stream[off2:off2+1536].reshape(12,128)*(2/np.sqrt(128))
    trained=np.asarray(W["fc2_w"])
    sim=trained@init2.T/np.outer(np.linalg.norm(trained,axis=1),np.linalg.norm(init2,axis=1))
    u,j=linear_sum_assignment(-sim)
    print("fc2 offset",off2,"mean assigned cosine",float(sim[u,j].mean()),"mapping",j.tolist())
    if extra==0:
        print("fc2 cosine matrix:\n",sim)
        print("Assigned row cosines:",sim[u,j])
        print("Best-versus-second-best gaps:",
              np.sort(sim,axis=1)[:,-1]-np.sort(sim,axis=1)[:,-2])
        initb=stream[off2+1536:off2+1548]*(2/np.sqrt(128))
        print("Trained biases:",W["fc2_b"])
        print("Matched initial biases:",initb[j])
        np.savez("/work/recovered_alignment.npz",
                 seed=np.array([seed]),fc1_offset=np.array([off]),fc2_offset=np.array([off2]),
                 init_fc1=init1,init_fc2=init2,init_fc2_b=initb,similarity=sim,mapping=j)
