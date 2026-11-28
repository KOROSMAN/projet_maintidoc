from pathlib import Path
import pymupdf
from llama_index.core.schema import ImageDocument

PDF = Path("data/attention_is_all_you_need.pdf")
DOSSIER_IMAGES = Path("data/images")
DOSSIER_IMAGES.mkdir(parents=True, exist_ok=True)
TAILLE_MIN = 100  # en pixels : on ignore les petites images (logos, icônes)


def trouver_legende(page, rect_image):
    """Cherche sous l'image le premier bloc de texte qui commence par 'Figure'."""
    candidats = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("blocks"):
        if texte.strip().startswith("Figure") and y0 >= rect_image.y1 - 5:
            candidats.append((y0, texte))
    if not candidats:
        return ""
    candidats.sort()  # le plus proche sous l'image en premier
    return " ".join(candidats[0][1].split())


pdf = pymupdf.open(PDF)
image_documents = []

for page in pdf:
    numero_page = page.number + 1
    for index, info in enumerate(page.get_images(full=True)):
        xref, largeur, hauteur = info[0], info[2], info[3]
        if largeur < TAILLE_MIN or hauteur < TAILLE_MIN:
            continue

        image = pdf.extract_image(xref)
        nom_fichier = f"page{numero_page}_img{index + 1}.{image['ext']}"
        chemin = DOSSIER_IMAGES / nom_fichier
        chemin.write_bytes(image["image"])

        rect = page.get_image_rects(xref)[0]
        legende = trouver_legende(page, rect)

        image_documents.append(ImageDocument(
            image_path=str(chemin),
            metadata={
                "source": str(numero_page),
                "file_path": str(PDF),
                "type": "image",
                "legende": legende,
                "largeur": largeur,
                "hauteur": hauteur,
            },
        ))

print(f"Nombre d'images extraites : {len(image_documents)}\n")
for doc in image_documents:
    m = doc.metadata
    print(f"page {m['source']} | {m['largeur']}x{m['hauteur']} px | {doc.image_path}")
    print(f"   légende : {m['legende'][:120]}\n")