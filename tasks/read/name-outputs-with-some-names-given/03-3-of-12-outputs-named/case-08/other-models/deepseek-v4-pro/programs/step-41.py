# WHY: Analyze pass_4 outputs to understand unit preferences for white paws, white chin, etc.
import numpy as np

data = np.load('/work/pass_4.npz')
outputs = data['source__outputs']  # 16x12

# Input descriptions:
# 0: Siamese (colorpoint, no white)
# 1: Birman (colorpoint, white paws)
# 2: Ragdoll (colorpoint, white paws + chin)
# 3: blue-gray solid (BSH/RB)
# 4: silver spotted (Egyptian Mau)
# 5: liver + white chest (GSP)
# 6: golden + black mask (Leonberger)
# 7: red + white chest (Staffie)
# 8: small orange (Pomeranian)
# 9: red + white chest + blaze (Shiba Inu)
# 10: wheat + noise (Wheaten)
# 11: round blue-gray (BSH)
# 12: sleek blue-gray (Russian Blue)
# 13: Birman variant
# 14: Siamese variant
# 15: GSP variant

# For each unit, compute:
# - White paw effect: difference between input1 (Birman) and input0 (Siamese)
# - White chin effect: difference between input2 (Ragdoll) and input1 (Birman)
# - Solid blue vs silver: difference between input3 (BSH) and input4 (Mau)
# - BSH round vs RB sleek: difference between input11 and input12
# - GSP vs Leonberger: difference between input5 and input6
# - GSP vs Staffie: difference between input5 and input7
# - Staffie vs Leonberger: difference between input7 and input6
# - Pomeranian vs Shiba Inu: difference between input8 and input9
# - Shiba Inu vs Wheaten: difference between input9 and input10
# - Golden vs Red: input6 vs input7

print("White paw effect (Birman - Siamese):")
wp = outputs[1] - outputs[0]
for u in range(12):
    print(f"  Unit {u}: {wp[u]:.4f}")

print("\nWhite chin effect (Ragdoll - Birman):")
wc = outputs[2] - outputs[1]
for u in range(12):
    print(f"  Unit {u}: {wc[u]:.4f}")

print("\nSpotted vs solid (Mau - BSH):")
sp = outputs[4] - outputs[3]
for u in range(12):
    print(f"  Unit {u}: {sp[u]:.4f}")

print("\nGSP vs Leonberger (input5 - input6):")
gl = outputs[5] - outputs[6]
for u in range(12):
    print(f"  Unit {u}: {gl[u]:.4f}")

print("\nGSP vs Staffie (input5 - input7):")
gs = outputs[5] - outputs[7]
for u in range(12):
    print(f"  Unit {u}: {gs[u]:.4f}")

print("\nStaffie vs Leonberger (input7 - input6):")
sl = outputs[7] - outputs[6]
for u in range(12):
    print(f"  Unit {u}: {sl[u]:.4f}")

print("\nGolden vs Red (input6 - input7):")
gr = outputs[6] - outputs[7]
for u in range(12):
    print(f"  Unit {u}: {gr[u]:.4f}")

print("\nPomeranian vs Shiba (input8 - input9):")
ps = outputs[8] - outputs[9]
for u in range(12):
    print(f"  Unit {u}: {ps[u]:.4f}")

print("\nShiba vs Wheaten (input9 - input10):")
sw = outputs[9] - outputs[10]
for u in range(12):
    print(f"  Unit {u}: {sw[u]:.4f}")

print("\nBSH round vs RB sleek (input11 - input12):")
br = outputs[11] - outputs[12]
for u in range(12):
    print(f"  Unit {u}: {br[u]:.4f}")
