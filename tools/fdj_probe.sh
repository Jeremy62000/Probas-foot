#!/usr/bin/env bash
set -e
cd /tmp/fdj
DB=spdv_mobile_offre.sqlite
Q="sqlite3 -header -column $DB"
EV=$($Q "select o.event_id from offer_1n2 o join comp c on c.comp_id=o.comp_ref where c.comp='Premier League' and o.match like 'Chelsea%' limit 1" | tail -1)
echo "### EVENT $EV"
$Q "select o.match,o.event_type,o.start_ts,o.fin_ts,o.market_count,o.betradar_id from offer_1n2 o where event_id=$EV"
echo "### MARCHES"
$Q "select m.market_id,m.lib,m.handicap,m.pari_type_ref pt,m.template_id tpl,m.status_ref st from market m where m.event_id=$EV and m.pari_type_ref in (1,2,3,4,5,6,7,11,17,23,34,35,37,38,46,63,78,84,86,87,91,152,169,174,277,417,433,89,9,168) order by m.pari_type_ref, m.sort_order"
echo "### BOUTONS"
$Q "select b.market_id mid,m.pari_type_ref pt,m.lib,m.handicap,b.lib blib,b.cote,b.pos,b.team,b.status st,b.outcome_id oid from buttons b join market m on m.market_id=b.market_id where m.event_id=$EV and m.pari_type_ref in (1,2,3,4,5,6,7,11,17,23,34,35,37,38,46,63,78,84,86,87,91,152,169,174,277,417,433,89,9,168) order by m.pari_type_ref,b.market_id,b.pos limit 700"
echo "### statuts / handicaps distincts Plus/Moins foot"
$Q "select distinct m.handicap from market m join offer_1n2 o on o.event_id=m.event_id join comp c on c.comp_id=o.comp_ref where c.sport_ref=100 and m.pari_type_ref=7 limit 40"
