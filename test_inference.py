import sys
sys.path.append('c:\\stable3d')

# This will trigger SF3D loading
import app
from PIL import Image

print("Model loaded via app import.")
img = Image.open('c:\\stable3d\\banka.png.png')

class DummyProgress:
    def __call__(self, progress, desc=""):
        print(f"Progress: {progress} - {desc}")

print("Starting 3D generation...")
try:
    res = app.generate_3d_model(
        img, 
        500, 
        "OBJ", 
        "1024", 
        "triangle", 
        False,  # estimate_illumination
        True,   # remove_bg
        True,   # flat_shading
        True,   # clean_floating
        progress=DummyProgress()
    )
    print("FINISHED:", res)
except Exception as e:
    import traceback
    traceback.print_exc()
