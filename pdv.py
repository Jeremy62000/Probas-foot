"""Cotes Parions Sport point de vente (FDJ) : liste officielle de l'offre au format PDF."""
import logging, re, sys, io, subprocess, tempfile
from sources import SESSION

log = logging.getLogger("pdv")
URL = "https://www.pointdevente.parionssport.fdj.fr/generated/game/sportpdvpdf/Liste_A4_offre.pdf"


def text(pdf_bytes):
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(pdf_bytes); f.flush()
        return subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True, text=True, check=True).stdout


if __name__ == "__main__":
    b = SESSION.get(URL, timeout=60).content
    t = text(b)
    for l in t.splitlines()[:700]:
        if l.strip():
            print("PDV|" + l)
