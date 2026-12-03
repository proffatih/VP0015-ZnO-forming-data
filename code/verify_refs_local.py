"""Verify every cited reference: the DOI resolves in Crossref and the Crossref title (title + subtitle)
matches the BibTeX title after normalisation. Generic client name; no personal data is sent.
Usage: python verify_refs_local.py manuscript/main.aux manuscript/refs.bib"""
import re, sys, json, time, html, unicodedata, urllib.request, urllib.parse

aux, bib = sys.argv[1], sys.argv[2]
cited = set()
for line in open(aux, encoding="utf-8", errors="ignore"):
    for m in re.finditer(r"\\citation\{([^}]*)\}", line):
        cited.update(k.strip() for k in m.group(1).split(","))
entries = {}
for blk in re.split(r"\n@", open(bib, encoding="utf-8").read()):
    m = re.match(r"@?\w+\{([^,]+),", blk)
    if not m:
        continue
    key = m.group(1).strip()
    t = re.search(r"\btitle\s*=\s*\{(.*?)\},?\s*\n", blk, re.S)
    d = re.search(r"\bdoi\s*=\s*\{(.*?)\}", blk)
    entries[key] = (t.group(1) if t else "", d.group(1) if d else "")


def norm(s):
    s = html.unescape(html.unescape(s))
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\\[a-zA-Z]+|[{}$_^\\]", " ", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "", s)


ok, bad = 0, []
for k in sorted(cited):
    if k not in entries:
        bad.append((k, "not in bib")); continue
    title, doi = entries[k]
    if not doi:
        bad.append((k, "no DOI")); continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "generic-research-client/1.0"})
        msg = json.load(urllib.request.urlopen(req, timeout=30))["message"]
    except Exception as e:
        bad.append((k, f"DOI lookup failed: {e}")); continue
    ct = " ".join(msg.get("title", [""])) + " " + " ".join(msg.get("subtitle", []))
    a, b = norm(title), norm(ct)
    if a and (a == b or a in b or b in a):
        ok += 1
    else:
        bad.append((k, f"title mismatch: bib='{title[:70]}' crossref='{ct[:70]}'"))
    time.sleep(0.2)
print(f"cited={len(cited)} verified={ok} problems={len(bad)}")
for k, why in bad:
    print(" -", k, ":", why)
