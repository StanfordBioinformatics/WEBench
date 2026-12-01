# WHY: Create simple breed templates and compute dot products with linear filters to see if known units align.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

# Define a function to create a template image
def create_template(body_color, head_color, ear_color, paw_color=None, spot_color=None, mask_color=None, size='medium'):
    # body_color, head_color, ear_color: (R,G,B) in standardized space? Let's use range [-2,2] like inputs.
    # We'll create a simple composition: body ellipse, head circle, ears triangles, paws rectangles at bottom.
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    # Body: ellipse centered at (40, 32) (lower center) with radii (20, 15) vertical x horizontal?
    # Let's put body center at (row=36, col=32), radii (18, 14)
    cy_body, cx_body = 36, 32
    body_mask = ((yy - cy_body)**2 / 18**2 + (xx - cx_body)**2 / 14**2) < 1
    # Head: circle at (row=18, col=32), radius 10
    cy_head, cx_head = 18, 32
    head_mask = ((yy - cy_head)**2 + (xx - cx_head)**2) < 10**2
    # Ears: two triangles above head
    ear_mask = np.zeros_like(body_mask)
    # Left ear: triangle at (12, 24) to (4, 20) to (8, 28) roughly
    # Use polygon approximation
    ear_left = ((yy - 10)**2 + (xx - 24)**2 < 6**2)  # simple circle for ear
    ear_right = ((yy - 10)**2 + (xx - 40)**2 < 6**2)
    ear_mask = ear_left | ear_right
    # Combine
    for ch in range(3):
        img[ch, body_mask] = body_color[ch]
        img[ch, head_mask] = head_color[ch]
        img[ch, ear_mask] = ear_color[ch]
    if paw_color is not None:
        # White paws: two rectangles at bottom (row 50-60, col 22-30 and 34-42)
        paw_mask = np.zeros_like(body_mask)
        paw_mask[50:62, 20:30] = True
        paw_mask[50:62, 34:44] = True
        for ch in range(3):
            img[ch, paw_mask] = paw_color[ch]
    if spot_color is not None:
        # Add random spots on body
        np.random.seed(0)
        for _ in range(30):
            r = np.random.randint(30, 48)
            c = np.random.randint(20, 44)
            rad = np.random.randint(2, 4)
            spot = ((yy - r)**2 + (xx - c)**2) < rad**2
            for ch in range(3):
                img[ch, spot] = spot_color[ch]
    if mask_color is not None:
        # Dark mask on face: darken the head area except maybe eyes
        mask = ((yy - 14)**2 + (xx - 32)**2 < 8**2)  # center of face
        for ch in range(3):
            img[ch, mask] = mask_color[ch]
    return img

# Define colors in standardized space: pixel in [0,255] -> x = (pixel/255 - 0.5)/0.25 => range [-2, 2].
# Some typical colors (approximate):
# Cream: (255, 230, 200) -> (1.0, 0.61, 0.13)
# Brown dark: (100, 60, 40) -> (-0.43, -1.06, -1.37)
# White: (255,255,255) -> 2.0
# Gray: (127,127,127) -> 0.0
# Silver: (200,200,210) -> (0.57,0.57,0.73)
# Blue-gray: (100,110,130) -> (-0.43,-0.22,0.13)
# Golden: (200,150,50) -> (0.57,-0.22,-1.37)
# Red/tan: (200,120,80) -> (0.57,-0.53,-1.06)
# Wheat: (220,190,140) -> (0.87,0.30,-0.43)
# Liver: (120,70,50) -> (-0.13,-0.82,-1.37)
# Black: (0,0,0) -> -2.0
# Let's define some
cream = np.array([1.0, 0.61, 0.13])
brown = np.array([-0.43, -1.06, -1.37])
white = np.array([2.0, 2.0, 2.0])
gray = np.array([0.0, 0.0, 0.0])
silver = np.array([0.57, 0.57, 0.73])
blue_gray = np.array([-0.43, -0.22, 0.13])
golden = np.array([0.57, -0.22, -1.37])
tan = np.array([0.57, -0.53, -1.06])
wheat = np.array([0.87, 0.30, -0.43])
liver = np.array([-0.13, -0.82, -1.37])
black = np.array([-2.0, -2.0, -2.0])
dark_brown = np.array([-1.0, -1.5, -2.0])
orange = np.array([1.0, -0.5, -1.5])
red = np.array([1.0, -1.0, -1.5])

# Create templates for each breed
templates = {}
# 0: Birman - cream body, brown points (face, ears, tail?), white paws
# We'll set body=cream, head=brown, ears=brown, paws=white
templates[0] = create_template(cream, brown, brown, paw_color=white)
# 1: British Shorthair - solid blue-gray, round face, no special markings
templates[1] = create_template(blue_gray, blue_gray, blue_gray)
# 2: Egyptian Mau - silver body with dark spots, sleek
templates[2] = create_template(silver, silver, silver, spot_color=black)
# 3: German Shorthaired Pointer - liver and white patched
# We'll do a body with patches: use body=liver, then add white patches?
# Simple: body=liver, head=liver, ears=liver, but add white patches manually later
templates[3] = create_template(liver, liver, liver)
# 4: Leonberger - large, golden, black mask
templates[4] = create_template(golden, golden, golden, mask_color=black)
# 5: Pomeranian - small, fluffy orange/sable, pointy ears
templates[5] = create_template(orange, orange, orange)  # small? adjust size
# 6: Ragdoll - colorpoint like Birman but maybe no white paws? Actually some have white.
# We'll do similar to Birman but without white paws? Or with white mittens?
templates[6] = create_template(cream, brown, brown)  # no white paws
# 7: Russian Blue - solid blue-gray, green eyes (not visible), sleek
templates[7] = create_template(blue_gray, blue_gray, blue_gray)
# 8: Shiba Inu - red/tan with white chest and face
templates[8] = create_template(tan, tan, tan)  # add white chest later
# 9: Siamese - cream body, dark brown points, no white paws
templates[9] = create_template(cream, dark_brown, dark_brown)
# 10: Staffordshire Bull Terrier - muscular, brindle or solid red
templates[10] = create_template(red, red, red)  # solid red for simplicity
# 11: Wheaten Terrier - wheat-colored, shaggy
templates[11] = create_template(wheat, wheat, wheat)

# Flatten templates and filters
temp_flat = np.zeros((12, 3*64*64), dtype=np.float64)
for j in range(12):
    temp_flat[j] = templates[j].ravel()
filt_flat = filters.reshape(12, -1)

# Compute dot products (score matrix)
S_dot = filt_flat @ temp_flat.T  # 12x12
print("Dot product matrix S_dot:")
print(np.round(S_dot, 2))

# Check known units
known = {0:0, 3:6, 5:3}
for u, j in known.items():
    print(f"Unit {u} (breed {j}): dot with breed {j} template = {S_dot[u,j]:.4f}, max dot = {np.max(S_dot[u]):.4f} for breed {np.argmax(S_dot[u])}")
