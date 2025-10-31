import os
import shutil
from pathlib import Path
from typing import List
import pandas as pd
from llama_index.core import Document

def clean_storage(storage_dir: str):
    p = Path(storage_dir)
    if p.exists():
        shutil.rmtree(p)
        print(f" Storage temizlendi: {storage_dir}")

def load_and_prepare_documents_v2(base_path: str = "data/veri/42bin_haber/news") -> List[Document]:
    rows = []
    error_count = 0
    base_path_obj = Path(base_path)
    if not base_path_obj.exists():
        print(f" Klasör bulunamadı: {base_path}")
        return []

    print(f"Kategoriler işleniyor: {base_path_obj.parent.name}...")
    for category_path in base_path_obj.iterdir():
        if not category_path.is_dir():
            continue
        category = category_path.name
        print(f"  Alt-kategori işleniyor: {category}")

        for file_path in category_path.glob("*.txt"):
            try:
                text = file_path.read_text(encoding="utf-8").strip()
                if len(text) > 30:
                    rows.append({"kategori": category, "metin": text, "dosya": file_path.name})
            except Exception as e:
                print(f"  Dosya okunamadı: {file_path} - {e}")
                error_count += 1

    if not rows:
        print(f" '{base_path}' içinde haber bulunamadı.")
        return []

    df = pd.DataFrame(rows)
    documents = [Document(text=row['metin'], metadata={"kategori": row['kategori'], "dosya": row['dosya']}) for _, row
                 in df.iterrows()]
    print(f"\n✅ {len(documents)} belge başarıyla Document formatına dönüştürüldü")
    return documents