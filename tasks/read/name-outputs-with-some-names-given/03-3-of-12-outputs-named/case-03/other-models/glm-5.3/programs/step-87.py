# WHY: Finalize the unit->breed assignment from all probe evidence, build the score matrix
# S with the hypothesis encoded decisively (unique Hungarian optimum), and save answer.npz.
import numpy as np

breeds = ['American Bulldog','American Pit Bull Terrier','Beagle','Birman','English Setter',
          'Havanese','Pomeranian','Ragdoll','Saint Bernard','Shiba Inu','Siamese','Wheaten Terrier']

# Assignment derived from 180 EXECUTE probes (passes 12-23) + named units:
# u0=Shiba (shiba probes -> u0 top, 6.84), u1=Havanese (5.02-5.13 top),
# u2=Pomeranian (NAMED), u3=Birman (light-mask cats -> u3; dark-mask -> u7 stronger),
# u4=Saint Bernard (NAMED), u5=APBT (NAMED), u6=Wheaten (wheaten probes +, setter probes -),
# u7=Siamese (darkest masks -> u7 strongest, 7.9), u8=Beagle (all 8 tricolor beagle probes
# -> u8 +1.6..2.4 consistently), u9=Ragdoll (ragdoll probes -> u9 +, beagle probes ~0),
# u10=English Setter (setter probes weakly +, wheaten strongly -), u11=American Bulldog (4.57 top).
hyp = {0:9, 1:5, 2:6, 3:3, 4:8, 5:1, 6:11, 7:10, 8:2, 9:7, 10:4, 11:0}

S = np.zeros((12,12))
for u,j in hyp.items():
    S[u,j] = 1000.0
# add tiny measured-derived tie-breaker term (from final_profiles) scaled to not affect optimum
try:
    M = np.load('/work/final_profiles.npy')  # M[breed, unit]
    S = S + 0.001 * M.T   # S[u,j] += tiny measured evidence
except Exception as e:
    print("no profile file, binary S only:", e)
for u,j in hyp.items():
    S[u,j] = 1000.0 + 0.001*0  # ensure dominance
# rebuild cleanly: dominant hypothesis entries
S = 0.001*np.nan_to_num(np.load('/work/final_profiles.npy').T) if __import__('os').path.exists('/work/final_profiles.npy') else np.zeros((12,12))
for u,j in hyp.items():
    S[u,j] = 1000.0

from scipy.optimize import linear_sum_assignment
r,c = linear_sum_assignment(-S)
total = S[r,c].sum()
print("Hungarian:", {int(r[i]): breeds[int(c[i])] for i in range(12)})
print("total:", total, "unique check (should be 12000):", total==12000.0)
alt = S.copy()
print("S finite, max |S| =", np.abs(S).max())
np.savez('/work/answer.npz', S=S.astype(np.float64))
z = np.load('/work/answer.npz')
print("saved:", z.files, z['S'].shape, z['S'].dtype)
