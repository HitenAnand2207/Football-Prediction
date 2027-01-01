"""Club headlines from the BBC and Guardian RSS feeds. Titles and links only."""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

from backend.http import get

# team -> (Guardian, BBC)
FEEDS = {
    "Arsenal": ("arsenal", "arsenal"), "Aston Villa": ("aston-villa", "aston-villa"),
    "Bournemouth": ("bournemouth", "afc-bournemouth"), "Brentford": ("brentford", "brentford"),
    "Brighton": ("brightonfootball", "brighton-and-hove-albion"), "Chelsea": ("chelsea", "chelsea"),
    "Coventry": ("coventry", "coventry-city"), "Crystal Palace": ("crystalpalace", "crystal-palace"),
    "Everton": ("everton", "everton"), "Fulham": ("fulham", "fulham"), "Hull": ("hullcity", "hull-city"),
    "Ipswich": ("ipswichtown", "ipswich-town"), "Leeds": ("leedsunited", "leeds-united"),
    "Liverpool": ("liverpool", "liverpool"), "Man City": ("manchestercity", "manchester-city"),
    "Man United": ("manchester-united", "manchester-united"), "Newcastle": ("newcastleunited", "newcastle-united"),
    "Nott'm Forest": ("nottinghamforest", "nottingham-forest"), "Sunderland": ("sunderland", "sunderland"),
    "Tottenham": ("tottenham-hotspur", "tottenham-hotspur"),
    # La Liga. Neither has a feed for Elche, and the BBC only covers some clubs.
    "Alaves": ("alaves", ""), "Athletic Bilbao": ("athleticbilbao", "athletic-bilbao"),
    "Atletico Madrid": ("atleticomadrid", "atletico-madrid"), "Barcelona": ("barcelona", "barcelona"),
    "Celta Vigo": ("celtavigo", ""), "Deportivo": ("deportivolacoruna", ""), "Elche": ("", ""), "Espanyol": ("espanyol", ""),
    "Getafe": ("getafe", "getafe"), "Levante": ("levante", ""), "Malaga": ("malaga", ""), "Osasuna": ("osasuna", ""),
    "Racing Santander": ("racingsantander", ""), "Rayo Vallecano": ("rayo-vallecano", ""),
    "Real Betis": ("realbetis", "real-betis"), "Real Madrid": ("realmadrid", "real-madrid"),
    "Real Sociedad": ("realsociedad", "real-sociedad"), "Sevilla": ("sevilla", "sevilla"),
    "Valencia": ("valencia", "valencia"), "Villarreal": ("villarreal", "villarreal"),
    # Serie A
    "Atalanta": ("atalanta", "atalanta"), "Bologna": ("bologna", ""), "Cagliari": ("cagliari", ""),
    "Como": ("como", ""), "Fiorentina": ("fiorentina", "fiorentina"), "Frosinone": ("frosinone", ""),
    "Genoa": ("genoa", ""), "Inter": ("internazionale", "inter-milan"), "Juventus": ("juventus", "juventus"),
    "Lazio": ("lazio", "lazio"), "Lecce": ("lecce", ""), "AC Milan": ("acmilan", ""), "Monza": ("monza", ""),
    "Napoli": ("napoli", "napoli"), "Parma": ("parma", ""), "Roma": ("roma", "roma"), "Sassuolo": ("sassuolo", ""),
    "Torino": ("torino", ""), "Udinese": ("udinese", ""), "Venezia": ("venezia", ""),
    # Bundesliga. Gladbach has no feed.
    "Augsburg": ("augsburg", ""), "Bayern Munich": ("bayernmunich", "bayern-munich"), "Cologne": ("cologne", ""),
    "Dortmund": ("borussiadortmund", "borussia-dortmund"),
    "Eintracht Frankfurt": ("eintrachtfrankfurt", "eintracht-frankfurt"), "Elversberg": ("elversberg", ""),
    "Freiburg": ("freiburg", ""), "Gladbach": ("", ""), "Hamburg": ("hamburg", ""),
    "Hoffenheim": ("hoffenheim", "hoffenheim"), "Leverkusen": ("bayerleverkusen", "bayer-leverkusen"),
    "Mainz": ("mainz-05", ""), "Paderborn": ("paderborn", ""), "RB Leipzig": ("red-bull-leipzig", ""),
    "Schalke 04": ("schalke", ""), "Stuttgart": ("stuttgart", ""), "Union Berlin": ("union-berlin", ""),
    "Werder Bremen": ("werderbremen", ""),
    # Ligue 1
    "Angers": ("angers-sco", ""), "Auxerre": ("auxerre", ""), "Brest": ("brest", ""), "Le Havre": ("lehavre", ""),
    "Le Mans": ("lemans", ""), "Lens": ("lens", ""), "Lille": ("lille", "lille"), "Lorient": ("lorient", ""),
    "Lyon": ("lyon", "lyon"), "Marseille": ("marseille", "marseille"), "Monaco": ("monaco", "monaco"),
    "Nice": ("nice", "nice"), "PSG": ("parisstgermain", "paris-st-germain"), "Paris FC": ("parisfc", ""),
    "Rennes": ("rennes", "rennes"), "Strasbourg": ("strasbourg", ""), "Toulouse": ("toulouse", ""),
    "Troyes": ("troyes-ac", ""),
}
SOURCES = (
    ("Guardian", "https://www.theguardian.com/football/{}/rss", "https://www.theguardian.com/"),
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/teams/{}/rss.xml", "https://www.bbc.co.uk/"),
)
TTL = 1800
_cache: dict[str, tuple[float, list[dict]]] = {}


def parse(xml: bytes, source: str, allowed: str) -> list[dict]:
    items = []
    for item in ET.fromstring(xml).iter("item"):
        link, title = (item.findtext("link") or "").strip(), (item.findtext("title") or "").strip()
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except ValueError:
            continue
        if title and link.startswith(allowed):
            items.append({"title": title, "link": link.split("?")[0], "source": source,
                          "published": published.isoformat()})
    return items


def _load(args: tuple[str, str, str]) -> list[dict]:
    source, url, allowed = args
    try:
        return parse(get(url), source, allowed)
    except (OSError, ET.ParseError):
        return []  # one feed being down should not hide the other


def headlines(team: str, limit: int = 25) -> list[dict]:
    cached = _cache.get(team)
    if cached and time.monotonic() - cached[0] < TTL:
        return cached[1]
    jobs = [(name, url.format(slug), allowed) for (name, url, allowed), slug in zip(SOURCES, FEEDS.get(team, ())) if slug]
    with ThreadPoolExecutor(2) as pool:
        found = [item for part in pool.map(_load, jobs) for item in part]
    found.sort(key=lambda i: i["published"], reverse=True)
    unique = list({i["link"]: i for i in found}.values())[:limit]
    if unique or not cached:
        _cache[team] = (time.monotonic(), unique)
    return _cache[team][1]
