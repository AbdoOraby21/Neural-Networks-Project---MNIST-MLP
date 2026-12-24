import base64, io
import numpy as np
from PIL import Image
from torchvision import datasets
from app import app

ds = datasets.MNIST("data", train=False, download=True)
client = app.test_client()

def dataurl(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# single digits straight from the test set
ok = 0
for i in range(100):
    img, label = ds[i]
    r = client.post("/predict", json={"image": dataurl(img.convert("L"))}).get_json()
    if r["text"] == str(label):
        ok += 1
print(f"single digits correct: {ok}/100")

# three digits side by side on one canvas
img_a, a = ds[0]
img_b, b = ds[1]
img_c, c = ds[7]
canvas = Image.new("L", (28 * 3 + 40, 40), 0)
canvas.paste(img_a.convert("L"), (5, 6)); canvas.paste(img_b.convert("L"), (45, 6)); canvas.paste(img_c.convert("L"), (85, 6))
r = client.post("/predict", json={"image": dataurl(canvas)}).get_json()
print("multi-digit expected", f"{a}{b}{c}", "got", r["text"], r["digits"])

# upload route (multipart)
buf = io.BytesIO(); ds[2][0].convert("L").save(buf, format="PNG"); buf.seek(0)
r = client.post("/predict", data={"file": (buf, "digit.png")}, content_type="multipart/form-data").get_json()
print("upload route expected", ds[2][1], "got", r["text"])
print("health", client.get("/health").get_json())
print("index status", client.get("/").status_code)
