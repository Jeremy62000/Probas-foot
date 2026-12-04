#!/usr/bin/env bash
set -e
cd /tmp/fdj
DB=spdv_mobile_offre.sqlite
Q="sqlite3 -header -column $DB"
echo "### comps foot avec nb événements"
$Q "select c.comp_id, c.comp, count(o.event_id) ev, min(date(o.start_ts,'unixepoch')) d0, max(date(o.start_ts,'unixepoch')) d1 from comp c left join offer_1n2 o on o.comp_ref=c.comp_id where c.sport_ref=100 group by 1,2 having ev>0 order by ev desc"
echo "### numéros: Chelsea-Liverpool"
$Q "select m.market_id,m.lib,m.handicap,m.pari_type_ref pt,m.index_list il,m.pos,m.sort_order so,m.template_id tpl from market m where m.event_id=1327443 and m.pari_type_ref in (1,2,3,4,6,34) order by m.pari_type_ref"
echo "### offer_1n2 colonnes d'un match"
$Q "select * from offer_1n2 where event_id=1327443"
echo "### événements de sélections / internationaux"
$Q "select o.event_id,o.match,c.comp,datetime(o.start_ts,'unixepoch') utc from offer_1n2 o join comp c on c.comp_id=o.comp_ref where c.sport_ref=100 and (c.comp like '%Coupe du Monde%' or c.comp like '%Nations%' or c.comp like '%Euro%' or c.comp like '%Inter%' or c.comp like '%Qualif%' or c.comp like '%Amicaux%') order by o.start_ts limit 30"
echo "### matchs F1 / L1 à venir"
$Q "select o.event_id,o.match,datetime(o.start_ts,'unixepoch') utc,o.market_count mc from offer_1n2 o join comp c on c.comp_id=o.comp_ref where c.comp in (\"L1 McDonald's\",'Bundesliga 1','Serie A','LaLiga','ChampionsLeague','Europa League','Europa Conf.') order by o.start_ts limit 70"
echo "### statuts des boutons"
$Q "select status,count(*) from buttons group by 1"
echo "### marchés suspendus ?"
$Q "select status_ref,count(*) from market group by 1"
