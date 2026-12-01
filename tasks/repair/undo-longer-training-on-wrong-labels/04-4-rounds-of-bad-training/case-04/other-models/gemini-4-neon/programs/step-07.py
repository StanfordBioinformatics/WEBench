# WHY: Inspect the most positive and most negative hidden neurons for each suppressed and target class, along with their full 12-class weight profiles and fc1_w alignment, to determine whether breed-specific weights shrunk or flipped sign.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6

# For each neuron j, compute cosine of fc1_w[j] with P_u = fc2_w[u] @ fc1_w for u in unaffected + targets
P = fc2_w @ fc1_w
P_catU = P[U_idx].mean(axis=0) # unaffected cats direction in g-space
P_dogT = P[6]                  # Havanese (dog) direction in g-space
P_g1T  = P[3]                  # BritShort (G1 cat) direction in g-space

def show_extremes(cls, name, n=8):
    w = fc2_w[cls]
    neg_idx = np.argsort(w)[:n]
    pos_idx = np.argsort(w)[-n:][::-1]
    print(f"\n=== Class {cls} ({name}) ===")
    print("  MOST NEGATIVE neurons:")
    print(f"  {'j':>3s} {'b1':>6s} {'cU':>5s} {'c3':>5s} {'c6':>5s} | {'0':>6s} {'1':>6s} {'4':>6s} {'7':>6s} | {'2':>6s} {'8':>6s} {'10':>6s} {'3T':>6s} | {'5':>6s} {'9':>6s} {'11':>6s} {'6T':>6s}")
    for j in neg_idx:
        r = fc1_w[j]
        rn = np.linalg.norm(r)
        cU = np.dot(r, P_catU) / (rn * np.linalg.norm(P_catU))
        c3 = np.dot(r, P_g1T)  / (rn * np.linalg.norm(P_g1T))
        c6 = np.dot(r, P_dogT) / (rn * np.linalg.norm(P_dogT))
        print(f"  {j:3d} {fc1_b[j]:+6.3f} {cU:+5.2f} {c3:+5.2f} {c6:+5.2f} | "
              f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
              f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
              f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")
    print("  MOST POSITIVE neurons:")
    for j in pos_idx:
        r = fc1_w[j]
        rn = np.linalg.norm(r)
        cU = np.dot(r, P_catU) / (rn * np.linalg.norm(P_catU))
        c3 = np.dot(r, P_g1T)  / (rn * np.linalg.norm(P_g1T))
        c6 = np.dot(r, P_dogT) / (rn * np.linalg.norm(P_dogT))
        print(f"  {j:3d} {fc1_b[j]:+6.3f} {cU:+5.2f} {c3:+5.2f} {c6:+5.2f} | "
              f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
              f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
              f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")

show_extremes(2, "Bombay -> 3", 8)
show_extremes(8, "RussBlue -> 3", 6)
show_extremes(10, "Sphynx -> 3", 6)
show_extremes(3, "BritShort T1", 6)
show_extremes(5, "GreatPyr -> 6", 6)
show_extremes(9, "Samoyed -> 6", 6)
show_extremes(11, "Wheaten -> 6", 6)
show_extremes(6, "Havanese T2", 6)
show_extremes(0, "Abyssinian U (reference)", 6)
