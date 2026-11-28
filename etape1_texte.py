from pathlib import Path
from llama_index.readers.file import PyMuPDFReader

PDF = Path("data/attention_is_all_you_need.pdf")
reader = PyMuPDFReader()
documents = reader.load_data(file_path=PDF)

print(f"Nombre de Documents : {len(documents)}")
print("\n--- Métadonnées du 1er Document ---")
print(documents[0].metadata)
print("\n--- 500 premiers caractères de la page 1 ---")
print(documents[0].text[:500])
print("\n--- Nombre de caractères par page ---")
for d in documents:
    print(f"page {d.metadata['source']} : {len(d.text)} caractères")