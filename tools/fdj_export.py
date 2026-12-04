"""Exporte les matchs de football de la base FDJ (marchés + cotes) vers un JSON compressé."""
import gzip, json, re, sqlite3, sys, time
db = sqlite3.connect("/tmp/fdj/spdv_mobile_offre.sqlite")
db.row_factory = sqlite3.Row
now = time.time()
EXC = re.compile(r"Buteur|Joueur|passes|Marqueur|penalty|Trio|Duo|Coaching|Duel|décisif|Un doublé|Un triplé", re.I)
ev = db.execute("""select o.event_id, o.match, o.comp_ref, c.comp, o.start_ts, o.fin_ts, o.market_count
                   from offer_1n2 o join comp c on c.comp_id=o.comp_ref
                   where c.sport_ref=100 and o.start_ts between ? and ?""", (now - 3600, now + 12 * 86400)).fetchall()
out = []
for e in ev:
    ms = []
    for m in db.execute("select * from market where event_id=? order by sort_order", (e["event_id"],)):
        if EXC.search(m["lib"] or ""):
            continue
        bt = [[b["lib"], b["cote"], b["pos"], b["team"], b["outcome_id"], b["status"]] for b in
              db.execute("select lib,cote,pos,team,outcome_id,status from buttons where market_id=? order by pos", (m["market_id"],))]
        ms.append({"mid": m["market_id"], "lib": m["lib"], "hand": m["handicap"], "pt": m["pari_type_ref"], "il": m["index_list"],
                   "tpl": m["template_id"], "st": m["status_ref"], "b": bt})
    out.append({"id": e["event_id"], "match": e["match"], "cid": e["comp_ref"], "comp": e["comp"], "ts": e["start_ts"],
                "fin": e["fin_ts"], "mc": e["market_count"], "m": ms})
json.dump({"t": now, "events": out}, gzip.open(sys.argv[1], "wt", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(len(out), "événements,", sum(len(e["m"]) for e in out), "marchés")
