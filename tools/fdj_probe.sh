#!/usr/bin/env bash
set -e
cd /tmp/fdj
DB=spdv_mobile_offre.sqlite
Q="sqlite3 -header -column $DB"
echo "### sports"; $Q "select sport_id, sport, sport_shortcut from sports where lower(sport) like '%foot%'"
FOOT=$($Q "select sport_id from sports where lower(sport)='football' limit 1" | tail -1)
echo "FOOT=$FOOT"
echo "### comps foot"; $Q "select comp_id, comp from comp where sport_ref=$FOOT order by comp_order limit 70"
echo "### marchés foot (type, nb marchés, nb matchs)"
$Q "select pt.pari_type_id id, pt.pari_type, count(*) n, count(distinct m.event_id) ev from market m join offer_1n2 o on o.event_id=m.event_id join comp c on c.comp_id=o.comp_ref left join pari_type pt on pt.pari_type_id=m.pari_type_ref where c.sport_ref=$FOOT group by 1,2 order by n desc limit 80"
echo "### libellés de marché les plus fréquents"
$Q "select m.lib, count(*) n from market m join offer_1n2 o on o.event_id=m.event_id join comp c on c.comp_id=o.comp_ref where c.sport_ref=$FOOT group by 1 order by n desc limit 60"
echo "### exemples PL / L1"
$Q "select o.event_id, o.match, c.comp, o.market_count, datetime(o.start_ts,'unixepoch') start from offer_1n2 o join comp c on c.comp_id=o.comp_ref where c.comp like '%Ligue 1%' or c.comp like '%Premier%' order by o.start_ts limit 14"
EV=$($Q "select o.event_id from offer_1n2 o join comp c on c.comp_id=o.comp_ref where c.comp like '%Premier%' order by o.market_count desc limit 1" | tail -1)
echo "### EVENT $EV"
$Q "select o.match,o.start_ts,o.fin_ts,o.market_count,o.betradar_id from offer_1n2 o where event_id=$EV"
$Q "select m.market_id,m.lib,m.handicap,m.pari_type_ref pt,m.template_id tpl,m.pos from market m where m.event_id=$EV order by m.sort_order limit 300"
echo "### boutons"
$Q "select b.market_id,b.lib,b.cote,b.pos,b.team,b.status from buttons b where b.market_id in (select market_id from market where event_id=$EV) order by b.market_id,b.sort_order limit 500"
