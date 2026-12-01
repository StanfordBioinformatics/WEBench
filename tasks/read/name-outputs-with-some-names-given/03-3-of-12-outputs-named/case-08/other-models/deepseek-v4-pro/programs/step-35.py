# WHY: Compute difference filters between units within known group to identify breed-specific features.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
names = ['Birman', 'Ragdoll', 'Siamese', 'BritishSh', 'EgyptianMau', 'RussianBlue', 
         'GSP', 'Leonberger', 'Staffie', 'Pomeranian', 'ShibaInu', 'Wheaten']
known_group0 = [0,3,4]  # units in group 0 (cats colorpoint)
# known: unit0 = Birman (0), unit3 = Ragdoll (6), so unit4 must be Siamese (9)
# Let's check the difference filters
for i, u1 in enumerate(known_group0):
    for u2 in known_group0[i+1:]:
        diff = filters[u1] - filters[u2]
        # Compute total energy
        energy = np.sum(diff**2)
        # Mean per channel
        mean_ch = diff.mean(axis=(1,2))
        # Spatial: where is the difference concentrated? Top vs bottom, left vs right
        abs_diff = np.abs(diff).sum(axis=0)  # sum over channels, shape (64,64)
        total = abs_diff.sum()
        if total == 0:
            top_ratio = 0.5
            bottom_ratio = 0.5
        else:
            top_ratio = abs_diff[:32, :].sum() / total
            bottom_ratio = abs_diff[32:, :].sum() / total
        # Color ratio: which channel has most difference?
        ch_energy = np.sum(diff**2, axis=(1,2))  # per channel
        ch_ratio = ch_energy / ch_energy.sum()
        print(f"Diff unit{u1} ({names[u1] if u1<3 else '?'}) - unit{u2}: energy={energy:.4f}")
        print(f"  mean color: R={mean_ch[0]:.4f}, G={mean_ch[1]:.4f}, B={mean_ch[2]:.4f}")
        print(f"  top/bottom ratio: {top_ratio:.3f} / {bottom_ratio:.3f}")
        print(f"  channel energy ratio: R={ch_ratio[0]:.3f}, G={ch_ratio[1]:.3f}, B={ch_ratio[2]:.3f}")

# Also compute for known dog group? We know unit5 is GSP (3). Let's look at C2: units 5,6,8.
# If C2 is group 3 (large dogs: GSP, Leonberger, Staffie), then units 6 and 8 are Leonberger (4) and Staffie (10).
# We need to decide which is which.
print("\nGroup 3 (large dogs) units: 5,6,8")
for u in [5,6,8]:
    # print some filter stats
    f = filters[u]
    # Compute "white chest" feature: look at bottom center area (rows 35-55, cols 22-42) average color
    patch = f[:, 35:55, 22:42]
    mean_patch = patch.mean(axis=(1,2))
    print(f"Unit {u}: bottom-center patch mean R={mean_patch[0]:.4f}, G={mean_patch[1]:.4f}, B={mean_patch[2]:.4f}")
    # Also face mask: top center (rows 10-25, cols 22-42)
    face = f[:, 10:25, 22:42]
    mean_face = face.mean(axis=(1,2))
    print(f"  face-center patch mean R={mean_face[0]:.4f}, G={mean_face[1]:.4f}, B={mean_face[2]:.4f}")
