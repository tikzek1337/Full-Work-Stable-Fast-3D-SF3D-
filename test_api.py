import os
import sys

import urllib.request
urllib.request.getproxies = lambda: {}

# Remove proxies to prevent httpx crash
for k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    if k in os.environ:
        del os.environ[k]
    if k.lower() in os.environ:
        del os.environ[k.lower()]

from gradio_client import Client, handle_file

print("Connecting to Gradio API...")
client = Client("http://127.0.0.1:7862")
print("Connected. Uploading banka.png.png...")
try:
    res = client.predict(
        handle_file("c:\\stable3d\\banka.png.png"),
        500,
        "FBX",
        "1024",
        "triangle",
        False,  # estimate_illumination
        True,   # remove_bg
        True,   # flat_shading
        False,  # export_textures
    )
    print("RESULT:", res)
except Exception as e:
    print("ERROR:", e)
