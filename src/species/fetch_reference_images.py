"""
Download reference photos for every code in config/species_list.csv from iNaturalist.

The labelling page (src/species/labeling_page.py) shows these photos next to
each crop, so a human labeller can compare a crop with known examples of the
species they are considering.  Photos come from iNaturalist's curated photos for
each taxon (taxon_photos), which usually include several colour phases.  Only
openly licensed photos are kept, and every photo's licence and attribution are
written to attribution.csv.

The photos are for internal labelling only.  Several Creative Commons licences
forbid commercial use or require attribution, so do not commit them to the
repository or put them in the paper.  The default output directory sits under
species_work/, which is gitignored.

You can also add your own photos (for example from your own dives): put JPEGs
in <out>/<code>/ and the labelling page picks them up.

Usage (needs outbound internet to api.inaturalist.org and static.inaturalist.org):
    python -m src.species.fetch_reference_images --out species_work/reference_images
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.species.label_with_claude import load_species

API = "https://api.inaturalist.org/v1"
USER_AGENT = "turtle_dm-reference-fetch/1.0"
OPEN_LICENSES = {"cc0", "cc-by", "cc-by-sa", "cc-by-nd", "cc-by-nc", "cc-by-nc-sa", "cc-by-nc-nd"}


def _get(url: str, params: dict | None = None):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    time.sleep(1.0)  # iNaturalist asks API clients to stay around one request per second
    return data


def find_taxon(name: str) -> dict | None:
    """Return the iNaturalist taxon whose scientific name matches *name* exactly."""
    res = json.loads(_get(f"{API}/taxa", {"q": name, "per_page": 10}))["results"]
    for t in res:
        if t.get("name", "").lower() == name.lower():
            return t
    # The name may be a synonym of the current taxon (e.g. Chromis multilineata is
    # now Azurina multilineata); iNaturalist then reports it as matched_term.
    for t in res:
        if t.get("matched_term", "").lower() == name.lower() and t.get("is_active", True):
            return t
    return None


def taxon_photos(taxon_id: int) -> list[dict]:
    res = json.loads(_get(f"{API}/taxa/{taxon_id}"))["results"]
    if not res:
        return []
    return [tp["photo"] for tp in res[0].get("taxon_photos", []) if "photo" in tp]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("species_work/reference_images"))
    p.add_argument("--per-code", type=int, default=6, help="Photos to keep per code.")
    a = p.parse_args()

    species = load_species()
    a.out.mkdir(parents=True, exist_ok=True)
    attr_path = a.out / "attribution.csv"
    done = set()
    if attr_path.exists():
        with open(attr_path) as fh:
            done = {r["code"] for r in csv.DictReader(fh)}
    new_file = not attr_path.exists()
    with open(attr_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["code", "file", "taxon", "taxon_id", "photo_id",
                                           "license", "attribution", "source_url"])
        if new_file:
            w.writeheader()
        for r in species.itertuples():
            if r.code in done:
                continue
            name = str(r.scientific_name).strip()
            if " or " in name:
                print(f"{r.code}: '{name}' names several taxa; the page shows related species instead")
                continue
            try:
                taxon = find_taxon(name)
                if taxon is None:
                    print(f"{r.code}: no exact iNaturalist match for '{name}'")
                    continue
                kept = 0
                for ph in taxon_photos(taxon["id"]):
                    lic = (ph.get("license_code") or "").lower()
                    if lic not in OPEN_LICENSES:
                        continue
                    url = ph.get("medium_url") or str(ph.get("url", "")).replace("square", "medium")
                    if not url:
                        continue
                    kept += 1
                    dest = a.out / r.code / f"{kept}.jpg"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(_get(url))
                    w.writerow(dict(code=r.code, file=f"{r.code}/{kept}.jpg", taxon=taxon["name"],
                                    taxon_id=taxon["id"], photo_id=ph.get("id"), license=lic,
                                    attribution=ph.get("attribution", ""),
                                    source_url=f"https://www.inaturalist.org/photos/{ph.get('id')}"))
                    fh.flush()
                    if kept == a.per_code:
                        break
                print(f"{r.code}: {kept} photos ({taxon['name']})")
            except Exception as e:  # noqa: BLE001 - report and move on to the next code
                print(f"{r.code}: failed ({e})")
    print(f"Done. Photos and attribution.csv in {a.out}. Re-run to retry codes with no photos.")


if __name__ == "__main__":
    main()
