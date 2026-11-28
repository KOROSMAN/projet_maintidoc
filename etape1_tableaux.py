from pathlib import Path
import pymupdf
from llama_index.core import Document

PDF = Path("data/attention_is_all_you_need.pdf")
DOSSIER_TABLEAUX = Path("data/tableaux")
DOSSIER_TABLEAUX.mkdir(parents=True, exist_ok=True)
ZOOM = 3  # résolution de la capture : 3 x 72 dpi = 216 dpi


def trouver_titre(page, rect_tableau):
    """Cherche AU-DESSUS du tableau le bloc de texte le plus proche qui commence par 'Table'."""
    candidats = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("blocks"):
        if texte.strip().startswith("Table") and y1 <= rect_tableau.y0 + 5:
            candidats.append((y1, texte))
    if not candidats:
        return ""
    candidats.sort(reverse=True)  # le plus proche au-dessus du tableau en premier
    return " ".join(candidats[0][1].split())


pdf = pymupdf.open(PDF)
tableaux = []

for page in pdf:
    numero_page = page.number + 1
    for index, tableau in enumerate(page.find_tables().tables):
        rect = pymupdf.Rect(tableau.bbox)
        titre = trouver_titre(page, rect)

        # 1) Version texte brute (Markdown) produite par PyMuPDF
        markdown = tableau.to_markdown()

        # 2) Capture image de la zone du tableau (avec une petite marge)
        zone = rect + (-5, -5, 5, 5)
        capture = page.get_pixmap(clip=zone, matrix=pymupdf.Matrix(ZOOM, ZOOM))
        chemin_image = DOSSIER_TABLEAUX / f"page{numero_page}_tableau{index + 1}.png"
        capture.save(chemin_image)

        tableaux.append(Document(
            text=f"{titre}\n\n{markdown}",
            metadata={
                "source": str(numero_page),
                "file_path": str(PDF),
                "type": "tableau",
                "titre": titre,
                "image_path": str(chemin_image),
                "lignes": tableau.row_count,
                "colonnes": tableau.col_count,
            },
        ))

print(f"Nombre de tableaux détectés : {len(tableaux)}\n")
for doc in tableaux:
    m = doc.metadata
    print(f"page {m['source']} | {m['lignes']} lignes x {m['colonnes']} colonnes | {m['image_path']}")
    print(f"   titre : {m['titre'][:110]}")

print("\n--- Markdown brut du tableau de la page 8 ---")
print(tableaux[1].text[:900])