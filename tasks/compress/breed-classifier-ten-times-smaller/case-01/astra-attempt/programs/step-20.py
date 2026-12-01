# WHY: Continue the existing weight-only coefficient optimization from its current factors.
import sys,time
sys.path.insert(0,"/work")
from pair_design import signed_pair_fit
t=time.time()
signed_pair_fit(out="/work/pair_factor_final.npz",iterations=2200,
                warm="/work/pair_factor_margin.npz",
                output_metric="/work/pair_candidate_design.npz")
print("Final coefficient optimization seconds:",round(time.time()-t,2))
