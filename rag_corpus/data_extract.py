import os, re, csv, hashlib
from datetime import datetime
import requests
from bs4 import BeautifulSoup

URLS = [
    # put your sklearn URLs here (f1_score, confusion_matrix, classification_report, etc.)
    "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html",
    "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html" ,
    "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html?utm_source=chatgpt.com",
    "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html" ,
    "https://scikit-learn.org/stable/modules/model_evaluation.html?utm_source=chatgpt.com" ,
    "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html?utm_source=chatgpt.com"


]

OUT_DIR = "rag_corpus/02_official_docs/sklearn"
HTML_DIR = os.path.join(OUT_DIR, "html")
TXT_DIR  = os.path.join(OUT_DIR, "txt")
MANIFEST = os.path.join(OUT_DIR, "manifest.csv")

os.makedirs(HTML_DIR, exist_ok=True)
os.makedirs(TXT_DIR, exist_ok=True)

def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:80] if s else "doc"

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def extract_main_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove scripts/styles/nav-like blocks
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # scikit-learn docs are Sphinx-based; main content is usually in one of these:
    main = soup.find("div", {"role": "main"}) \
        or soup.find("div", class_="document") \
        or soup.find("div", class_="body") \
        or soup.body

    text = main.get_text("\n", strip=True) if main else soup.get_text("\n", strip=True)

    # Light cleanup
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)

rows = []
for i, url in enumerate(URLS, start=1):
    r = requests.get(url, timeout=30)
    r.raise_for_status()

    html_bytes = r.content
    html_hash = sha256_bytes(html_bytes)
    html = html_bytes.decode(r.encoding or "utf-8", errors="ignore")

    title = BeautifulSoup(html, "html.parser").title.get_text(strip=True) if BeautifulSoup(html, "html.parser").title else f"sklearn_doc_{i}"
    doc_id = f"sklearn_{i:02d}_{slugify(title)}"

    html_path = os.path.join(HTML_DIR, f"{doc_id}.html")
    txt_path  = os.path.join(TXT_DIR,  f"{doc_id}.txt")

    with open(html_path, "wb") as f:
        f.write(html_bytes)

    clean_text = extract_main_text(html)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(clean_text)

    rows.append({
        "doc_id": doc_id,
        "title": title,
        "url": url,
        "type": "html+txt",
        "source": "scikit-learn official docs",
        "date_added": datetime.now().strftime("%Y-%m-%d"),
        "path_html": html_path,
        "path_txt": txt_path,
        "sha256_html": html_hash,
        "tags": "sklearn,metrics,f1,confusion_matrix,evaluation",
        "license": "check_sklearn_docs_license"
    })

with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"Saved {len(rows)} docs to {OUT_DIR}")
print(f"Manifest: {MANIFEST}")
