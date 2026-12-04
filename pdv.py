"""Cotes Parions Sport point de vente (FDJ) : liste officielle de l'offre au format PDF."""
import logging, re, sys, io
from sources import SESSION

log = logging.getLogger("pdv")
URL = "https://www.pointdevente.parionssport.fdj.fr/generated/game/sportpdvpdf/Liste_A4_offre.pdf"


def lines(pdf_bytes):
    import pdfplumber
    out = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for pg in pdf.pages:
            ws = pg.extract_words(x_tolerance=1.5, keep_blank_chars=False, use_text_flow=False)
            rows = {}
            for w in ws:
                rows.setdefault(round(w["top"] / 3), []).append(w)
            for k in sorted(rows):
                r = sorted(rows[k], key=lambda w: w["x0"])
                out.append([(round(w["x0"]), w["text"]) for w in r])
    return out


if __name__ == "__main__":
    b = SESSION.get(URL, timeout=60).content
    print("taille", len(b))
    for l in lines(b)[:400]:
        print("PDV|", l)
