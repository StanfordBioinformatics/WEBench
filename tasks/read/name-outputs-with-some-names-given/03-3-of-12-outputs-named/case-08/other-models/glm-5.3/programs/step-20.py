# WHY: Analyze B1 and B2 results: per-probe top units, and per-unit best probes, to see which
# feature ablations drive each unit, and check consistency with the fc2 cosine clusters and knowns.
import numpy as np
d1=np.load('/work/pass_5.npz'); d2=np.load('/work/pass_6.npz')
O1=d1[[k for k in d1.files if 'output' in k][0]]
O2=d2[[k for k in d2.files if 'output' in k][0]]
n1=['shiba','shiba_nour','red_ur','wheat_ur','cream_spitz','tiny_orange','tiny_longfluff','wheat_spitz','wheaten_bf','wheat_terrier','orange_bf','cream_bf','small_shiba','small_wheat_ur','wavy_wheaten','pom_plume']
n2=['leo_mask_mane','leo_nomask','leo_sleek','fawn_chest','brindle_fawn','black_chest','blue_staffy','brindle_long','dark_mask','leo2','red_muzzle','leo3','plush_mask','brindle_dense','light_mask','leo4']
print("=== B1 (spitz/terrier ablations): rows probes, cols units ===")
hdr='probe'.ljust(14)+''.join(f"u{u:02d}".rjust(7) for u in range(12))
print(hdr)
for i,nm in enumerate(n1):
    print(nm.ljust(14)+''.join(f"{O1[i,u]:+.2f}".rjust(7) for u in range(12)))
print("\n=== B2 (leo/staffy ablations) ===")
print(hdr)
for i,nm in enumerate(n2):
    print(nm.ljust(14)+''.join(f"{O2[i,u]:+.2f}".rjust(7) for u in range(12)))
