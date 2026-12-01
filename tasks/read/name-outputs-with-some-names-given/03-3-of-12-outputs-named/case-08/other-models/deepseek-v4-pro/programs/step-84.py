# WHY: Analyze pass_7 to assign units within groups B, C, D.
import numpy as np

data = np.load('/work/pass_7.npz')
outputs = data['source__outputs']  # 16x12

# Input indices:
# 0: BSH-like
# 1: RB-like
# 2: Mau-like
# 3: BSH var
# 4: RB var
# 5: Mau var
# 6: Pom-like
# 7: Shiba-like
# 8: Wheaten-like
# 9: Shiba var (no white chest)
# 10: Wheaten var (erect ears)
# 11: Pom var (floppy ears)
# 12: GSP-like
# 13: Leon-like
# 14: Staffie-like (white chest)
# 15: Staffie var (no white chest)

# Group B cats: units 1,2,7 -> breeds BSH(1), RB(7), Mau(2)
print("Group B units on cat inputs:")
for u in [1,2,7]:
    bsh_scores = [outputs[0,u], outputs[3,u]]
    rb_scores = [outputs[1,u], outputs[4,u]]
    mau_scores = [outputs[2,u], outputs[5,u]]
    print(f"Unit {u}: BSH mean={np.mean(bsh_scores):.4f}, RB mean={np.mean(rb_scores):.4f}, Mau mean={np.mean(mau_scores):.4f}")

# Group C dogs: units 9,10,11 -> breeds Pom(5), Shiba(8), Wheaten(11)
print("\nGroup C units on dog inputs:")
for u in [9,10,11]:
    pom_scores = [outputs[6,u], outputs[11,u]]
    shiba_scores = [outputs[7,u], outputs[9,u]]
    wheaten_scores = [outputs[8,u], outputs[10,u]]
    print(f"Unit {u}: Pom mean={np.mean(pom_scores):.4f}, Shiba mean={np.mean(shiba_scores):.4f}, Wheaten mean={np.mean(wheaten_scores):.4f}")

# Group D large dogs: units 5,6,8 -> breeds GSP(3), Leon(4), Staffie(10)
print("\nGroup D units on large dog inputs:")
for u in [5,6,8]:
    gsp_scores = [outputs[12,u]]
    leon_scores = [outputs[13,u]]
    staffie_scores = [outputs[14,u], outputs[15,u]]
    print(f"Unit {u}: GSP={gsp_scores[0]:.4f}, Leon={leon_scores[0]:.4f}, Staffie mean={np.mean(staffie_scores):.4f}")

# Also check known units for sanity
print("\nKnown units check:")
print(f"Unit 0 (Birman) on Birman-like? Actually no Birman input here. But let's see its max.")
print(f"Unit 3 (Ragdoll) max input: {np.argmax(outputs[:,3])} with logit {np.max(outputs[:,3]):.4f}")
print(f"Unit 5 (GSP) max input: {np.argmax(outputs[:,5])} with logit {np.max(outputs[:,5]):.4f}")
