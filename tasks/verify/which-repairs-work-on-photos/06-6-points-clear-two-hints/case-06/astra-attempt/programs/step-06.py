# WHY: Verify exact damage relationships and correction-strength comparisons before choosing verdicts.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
m=np.array([d[:,:128].mean(1) for d in D1])
r=D2[6]-(160/153)*D2[0]
r_no_bias=r.copy(); r_no_bias[5,-1]=0
print("Candidate 6: residual after scaling candidate 0")
print("bias[5] addition:",r[5,-1],"norm of all other residual entries:",np.linalg.norm(r_no_bias))

clean2=B+D2[2]
clean2[0,-1]-=1.35
p=np.arange(12);p[[0,10]]=p[[10,0]];p[[4,9]]=p[[9,4]]
print("Candidate 8 versus .8375 * debiased candidate 2 + .1625 * paired-row mixture:")
print("residual norm:",np.linalg.norm(B+D2[8]-(.8375*clean2+.1625*clean2[p])))

print("\nMean-step projection ratios:")
for j in [4,7,9]:
    alpha=np.dot(m[j],m[0])/np.dot(m[0],m[0])
    resid=np.linalg.norm(m[j]-alpha*m[0])
    print(j,"projection onto candidate 0 step:",alpha,"orthogonal row-mean norm:",resid)
print("First-layer row-mean correction norms:",np.linalg.norm(m,axis=1)*np.sqrt(128))

# Compare weight-space mean-shift deviations under an explicit proxy, not a recovered healthy head.
# Candidate 0 scaled by 1/.765 is used only as a sensitivity reference.
ref=m[0]/.765
importance=np.linalg.norm(B[:,:128],axis=0)
for j in range(10):
    e=m[j]-ref
    print(j,"unweighted / output-column-weighted mean-step discrepancy:",
          np.linalg.norm(e)*np.sqrt(128),
          np.linalg.norm(e*importance)*np.sqrt(128))
print("No network evaluations or hidden-photograph tests were performed.")
