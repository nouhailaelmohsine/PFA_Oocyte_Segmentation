import json
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

YOLO_DIR = PROJECT_ROOT / "data" / "yolo"

JSON_DIR = YOLO_DIR / "annotations_json"

IMAGES_DIR = YOLO_DIR / "images"

LABELS_DIR = YOLO_DIR / "labels"

TRAIN_IMAGES = IMAGES_DIR / "train"
VAL_IMAGES = IMAGES_DIR / "val"
TEST_IMAGES = IMAGES_DIR / "test"

TRAIN_LABELS = LABELS_DIR / "train"
VAL_LABELS = LABELS_DIR / "val"
TEST_LABELS = LABELS_DIR / "test"

for folder in [TRAIN_LABELS, VAL_LABELS, TEST_LABELS]:
    folder.mkdir(parents=True, exist_ok=True)

# ============================================================
# NORMALISATION DES LABELS
# ============================================================

LABEL_MAP = {
    "OOP": 0,
    "OOP (Ooplasme)": 0,
    "OOP(Ooplasme)": 0,
    "OOP \n(Ooplasme)": 0,

    "PVS": 1,
    "PVS (Espace Périvitellin)": 1,
    "PVS(Espace Périvitellin)": 1,
    "PVS (Espace \nPérivitellin)": 1,

    "ZP": 2,
    "ZP(zone pellucida)": 2,
    "ZP (Zone Pellucida)": 2,

    "PBI": 3,
    "PBI(corps polaire)": 3,
    "PBI (corps polaire)": 3,
}

# ============================================================
# TROUVER LE DOSSIER LABEL
# ============================================================

def get_label_folder(image_name):

    if (TRAIN_IMAGES / image_name).exists():
        return TRAIN_LABELS

    if (VAL_IMAGES / image_name).exists():
        return VAL_LABELS

    if (TEST_IMAGES / image_name).exists():
        return TEST_LABELS

    return None


# ============================================================
# CONVERSION
# ============================================================

json_files = sorted(JSON_DIR.glob("*.json"))

print("=" * 60)
print(f"Nombre de fichiers JSON trouvés : {len(json_files)}")
print("=" * 60)

converted = 0
ignored = 0
unknown_labels = set()

for json_file in json_files:

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_name = Path(data["imagePath"]).name

    label_folder = get_label_folder(image_name)

    if label_folder is None:
        print(f"[IGNORÉ] Image introuvable : {image_name}")
        ignored += 1
        continue

    width = data["imageWidth"]
    height = data["imageHeight"]

    output_txt = label_folder / (Path(image_name).stem + ".txt")

    lines = []

    for shape in data["shapes"]:

        label = shape["label"].replace("\n", " ").strip()

        label = " ".join(label.split())

        if label not in LABEL_MAP:
            unknown_labels.add(label)
            continue

        class_id = LABEL_MAP[label]

        coords = []

        for x, y in shape["points"]:

            x = x / width
            y = y / height

            coords.append(f"{x:.6f}")
            coords.append(f"{y:.6f}")

        line = f"{class_id} " + " ".join(coords)

        lines.append(line)

    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    converted += 1

print("\n")
print("=" * 60)
print("RÉSUMÉ")
print("=" * 60)

print(f"JSON convertis : {converted}")
print(f"JSON ignorés   : {ignored}")

if unknown_labels:
    print("\nClasses inconnues détectées :")
    for lbl in sorted(unknown_labels):
        print(" -", lbl)
else:
    print("\nToutes les classes ont été reconnues.")

print("=" * 60)
print("Conversion terminée.")