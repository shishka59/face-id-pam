import cv2, os, sys, time, zipfile, glob
import numpy as np
import pandas as pd
from collections import deque
from insightface.app import FaceAnalysis

def imread_cyr(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

app = FaceAnalysis(
    name='buffalo_l',
    providers=['CUDAExecutionProvider',
'CPUExecutionProvider']
)
app.prepare(ctx_id=0, det_size=(640, 640))

FOLDER = "known_faces"
if not os.path.isdir(FOLDER) or not os.listdir(FOLDER):
    os.makedirs(FOLDER, exist_ok=True)
    with zipfile.ZipFile("фото.zip") as z:
        z.extractall(FOLDER)
    print("Фото распакованы в", FOLDER)

xlsx = glob.glob("*.xlsx") + glob.glob("*.XLSX")
df = pd.read_excel(xlsx[0], header=None, names=["file", "fam"])

files_dict = {f.lower().replace(" ", ""): f for f in os.listdir(FOLDER)}
fam_embeddings = {}

for _, row in df.iterrows():
    fam = str(row["fam"]).strip()
    key = str(row["file"]).strip().lower().replace(" ", "")
    real = files_dict.get(key)

    img = imread_cyr(os.path.join(FOLDER, real))

    faces = app.get(img)
    if len(faces) > 0:

        if fam not in fam_embeddings:
            fam_embeddings[fam] = []
        fam_embeddings[fam].append(faces[0].normed_embedding)

if not fam_embeddings:
    print("Не нашли ни одного лица в эталонных фото")
    sys.exit()

centroids = {fam: np.mean(embs, axis=0) for fam, embs in fam_embeddings.items()}
print("Список доступных операторов:", list(centroids.keys()))

op = sys.argv[1] if len(sys.argv) > 1 else input("Оператор: ")
if op not in centroids:
    print("Нет такого:", op, "| есть:", list(centroids.keys()))
    sys.exit()

cam = cv2.VideoCapture(1)

buf = deque(maxlen=5)
t0 = None
POROG = 0.45


while True:
    ok, kadr = cam.read()
    if not ok: break

    faces = app.get(kadr)
    tekushee = None
    ramka = None
    if len(faces) > 0:
        # Берём самое крупное лицо в кадре
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = map(int, face.bbox)
        ramka = (x1, y1, x2 - x1, y2 - y1)

        # Сравниваем эмбеддинг с эталонами
        emb = face.normed_embedding
        sims = {fam: np.dot(emb, cent) for fam, cent in centroids.items()}
        luchshaya_fam = max(sims, key=sims.get)

        if sims[luchshaya_fam] >= POROG:
            tekushee = luchshaya_fam

    buf.append(tekushee)

    viden = op if buf.count(op) >= 3 else (buf[-1] if buf[-1] else None)

    if viden == op:
        if t0 is None: t0 = time.time()
    else:
        t0 = None

    pus = t0 is not None and (time.time() - t0 >= 2)
    cvet = (0, 255, 0) if pus else (0, 0, 255)
    if ramka:
        x, y, w, h = ramka
        cv2.rectangle(kadr, (x, y), (x + w, y + h), cvet, 2)
        cv2.putText(kadr, viden or "?", (x, y - 10), 0, 0.7, cvet, 2)

    cv2.putText(kadr, "OK" if pus else "NET", (20, 40), 0, 1, cvet, 3)
    cv2.imshow("EyeCar", kadr)
    print("Едем" if pus else "Нет доступа", "|", viden)
cv2.waitKey()
cam.release()
cv2.destroyAllWindows()