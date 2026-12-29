"""
Build a self-contained HTML page for human labelling of the validation crops.

The page shows one crop at a time.  The labeller types to filter the code list
(codes from config/species_list.csv plus unknown_fish, off_target, not_fish),
moves with the arrow keys and presses Enter to assign a code.  While a code is
highlighted, its reference photos appear beside the crop.  Family-level
`_unid` codes also show one photo of each related species on the list.

The page never contains model labels: it reads only the crop list in
validation/expert_labels.csv, the crop images, the species list and the
reference photos.  Labels autosave in the browser and are exported as a CSV in
the expert_labels.csv format (plus confidence, rater and seconds per crop), so
two people can each label their own copy of the page independently.

Keys: type to filter, Up/Down to move, Enter to assign and go to the next crop,
1/2/3 to set confidence (high/medium/low), [ and ] for previous/next crop,
Esc to clear the filter.

Usage:
    python -m src.species.fetch_reference_images --out species_work/reference_images
    python -m src.species.labeling_page --work species_work/gp4 \\
        --ref-dir species_work/reference_images
Then send <work>/validation/labeling_page.html to each labeller.  It works
offline in any recent browser; nothing is uploaded anywhere.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import pandas as pd

from src.species.label_with_claude import EXTRA_CODES, load_species

EXTRA_INFO = {
    "unknown_fish": "Clearly a fish, but you cannot place it in any code",
    "off_target": "A fish is visible, but the crop is not centred on it",
    "not_fish": "No fish at the centre (coral, debris, robot, diver, blur)",
}


def _jpeg_b64(path: Path, max_px: int) -> str | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    s = max_px / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _is_binomial(name: str) -> bool:
    parts = name.split()
    return len(parts) == 2 and parts[0][:1].isupper() and parts[1].islower()


def _related(species: pd.DataFrame) -> dict[str, list[str]]:
    """Species codes on the list that a non-binomial code covers."""
    out = {}
    for r in species.itertuples():
        sci = str(r.scientific_name)
        if _is_binomial(sci):
            continue
        names = [n.strip() for n in sci.split(" or ")]
        rel = []
        for s in species.itertuples():
            ss = str(s.scientific_name)
            if s.code == r.code or not _is_binomial(ss):
                continue
            if any(ss.startswith(n + " ") or s.family == n for n in names):
                rel.append(s.code)
        out[r.code] = rel
    return out


def _references(ref_dir: Path | None, codes: list[str], max_per_code: int, px: int):
    refs = {c: [] for c in codes}
    if ref_dir is None or not ref_dir.exists():
        return refs
    credit = {}
    attr = ref_dir / "attribution.csv"
    if attr.exists():
        with open(attr) as fh:
            for row in csv.DictReader(fh):
                credit[row["file"]] = f"{row['attribution']} ({row['license']}), iNaturalist"
    for c in codes:
        d = ref_dir / c
        if not d.is_dir():
            continue
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for f in files[:max_per_code]:
            img = _jpeg_b64(f, px)
            if img:
                refs[c].append({"img": img, "credit": credit.get(f"{c}/{f.name}", "local photo")})
    return refs


def build(work: Path, ref_dir: Path | None, out: Path, crop_px: int, ref_px: int,
          refs_per_code: int) -> None:
    vdir = work / "validation"
    ids = pd.read_csv(vdir / "expert_labels.csv")["crop_id"].astype(str).tolist()
    crops = []
    for cid in ids:
        img = _jpeg_b64(vdir / "crops" / f"{cid}.png", crop_px)
        if img is None:
            print(f"warning: missing crop image {cid}")
            continue
        crops.append({"id": cid, "img": img})

    species = load_species()
    related = _related(species)
    codes = []
    for c in EXTRA_CODES:
        codes.append(dict(code=c, common=EXTRA_INFO.get(c, c), sci="", family="",
                          group="Not identifiable", related=[]))
    for r in species.itertuples():
        codes.append(dict(code=r.code, common=r.common_name, sci=str(r.scientific_name),
                          family=r.family, group=r.functional_group,
                          related=related.get(r.code, [])))
    refs = _references(ref_dir, [c["code"] for c in codes], refs_per_code, ref_px)
    n_with_refs = sum(bool(v) for v in refs.values())

    page_id = hashlib.sha256("|".join(c["id"] for c in crops).encode()).hexdigest()[:10]
    data = dict(page_id=page_id, crops=crops, codes=codes, refs=refs)
    html = _TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    out.write_text(html)
    print(f"{out}: {len(crops)} crops, {len(codes)} codes, "
          f"{n_with_refs} codes with reference photos, {out.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, default=None,
                   help="Reference photos from fetch_reference_images (optional).")
    p.add_argument("--out", type=Path, default=None,
                   help="Default: <work>/validation/labeling_page.html")
    p.add_argument("--crop-px", type=int, default=520)
    p.add_argument("--ref-px", type=int, default=420)
    p.add_argument("--refs-per-code", type=int, default=6)
    a = p.parse_args()
    out = a.out or a.work / "validation" / "labeling_page.html"
    build(a.work, a.ref_dir, out, a.crop_px, a.ref_px, a.refs_per_code)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Fish labelling</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.4 system-ui, sans-serif; color: #1d2329; background: #f4f5f7; }
  header { display: flex; gap: 16px; align-items: center; padding: 8px 16px; background: #fff;
           border-bottom: 1px solid #d8dbe0; }
  header .grow { flex: 1; }
  main { display: grid; grid-template-columns: 540px 340px 1fr; gap: 12px; padding: 12px; height: calc(100vh - 50px); }
  section { background: #fff; border: 1px solid #d8dbe0; border-radius: 6px; padding: 10px; overflow: auto; }
  #crop { width: 100%; border-radius: 4px; background: #000; display: block; }
  .row { display: flex; gap: 8px; align-items: center; margin-top: 8px; flex-wrap: wrap; }
  #current { font-weight: 600; }
  #search { width: 100%; padding: 6px 8px; font-size: 15px; }
  .grp { margin: 10px 0 2px; font-size: 12px; text-transform: uppercase; color: #5b6570; letter-spacing: .04em; }
  .code { padding: 4px 6px; border-radius: 4px; cursor: pointer; }
  .code small { color: #5b6570; }
  .code.hl { background: #dce9f7; }
  .code.sel { outline: 2px solid #2a6db0; }
  #refs { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 8px; }
  #refs figure { margin: 0; }
  #refs img { width: 100%; border-radius: 4px; cursor: zoom-in; }
  #refs figcaption { font-size: 11px; color: #5b6570; }
  #overlay { position: fixed; inset: 0; background: rgba(0,0,0,.85); display: none; align-items: center;
             justify-content: center; cursor: zoom-out; }
  #overlay img { max-width: 92vw; max-height: 92vh; }
  button { padding: 4px 10px; }
  .conf label { margin-right: 6px; }
  .muted { color: #5b6570; font-size: 12px; }
</style></head>
<body>
<header>
  <strong>Fish labelling</strong>
  <label>Your name <input id="rater" size="14"></label>
  <span id="progress"></span>
  <span class="grow"></span>
  <label class="muted">Resume from CSV <input type="file" id="importer" accept=".csv"></label>
  <button id="export">Download CSV</button>
</header>
<main>
  <section>
    <img id="crop" alt="crop">
    <div class="row"><button id="prev">[ Previous</button><button id="next">Next ]</button>
      <span>Label: <span id="current">none</span></span></div>
    <div class="row conf">Confidence:
      <label><input type="radio" name="conf" value="high"> 1 high</label>
      <label><input type="radio" name="conf" value="medium"> 2 medium</label>
      <label><input type="radio" name="conf" value="low"> 3 low</label></div>
    <div class="row"><input id="notes" placeholder="Notes (optional)" style="flex:1"></div>
    <p class="muted">Label the fish at the centre of the crop. Use a family-level _unid code
    rather than guessing a species. Type to filter codes, Up/Down to move, Enter to assign,
    1/2/3 for confidence, [ and ] to move between crops, Esc to clear the filter.
    Labels save in this browser automatically; download the CSV when you finish.</p>
  </section>
  <section>
    <input id="search" placeholder="Type to filter codes" autocomplete="off">
    <div id="list"></div>
  </section>
  <section>
    <div id="refhead"><span class="muted">Highlight a code to see reference photos.</span></div>
    <div id="refs"></div>
  </section>
</main>
<div id="overlay"><img id="big" alt=""></div>
<script>
const D = __DATA__;
const byCode = Object.fromEntries(D.codes.map(c => [c.code, c]));
const $ = id => document.getElementById(id);
let rater = localStorage.getItem("tdm_rater") || "";
let labels = {}, idx = 0, hl = 0, shown = [], shownAt = Date.now();

const storeKey = () => "tdm_" + D.page_id + "_" + rater;
function load() { labels = JSON.parse(localStorage.getItem(storeKey()) || "{}"); }
function save() { localStorage.setItem(storeKey(), JSON.stringify(labels)); }
function entry() { const id = D.crops[idx].id; return labels[id] || (labels[id] = {code: "", confidence: "", notes: "", seconds: 0}); }
function addTime() { const e = entry(); e.seconds += (Date.now() - shownAt) / 1000; shownAt = Date.now(); }

function go(i) {
  if (D.crops.length === 0) return;
  addTime(); save();
  idx = Math.max(0, Math.min(D.crops.length - 1, i));
  shownAt = Date.now();
  const e = entry();
  $("crop").src = D.crops[idx].img;
  $("current").textContent = e.code || "none";
  $("notes").value = e.notes || "";
  document.querySelectorAll("input[name=conf]").forEach(r => r.checked = (r.value === e.confidence));
  const done = D.crops.filter(c => labels[c.id] && labels[c.id].code).length;
  $("progress").textContent = `Crop ${idx + 1} of ${D.crops.length} · ${done} labelled`;
  $("search").value = ""; hl = 0; renderList(); $("search").focus();
}

function matches(c, q) {
  if (!q) return true;
  return [c.code, c.common, c.sci, c.family].join(" ").toLowerCase().includes(q);
}
function renderList(scroll = true) {
  const q = $("search").value.trim().toLowerCase();
  shown = D.codes.filter(c => matches(c, q));
  hl = Math.min(hl, Math.max(0, shown.length - 1));
  const cur = entry().code;
  let html = "", lastGroup = null;
  shown.forEach((c, i) => {
    if (c.group !== lastGroup) { html += `<div class="grp">${c.group.replace(/_/g, " ")}</div>`; lastGroup = c.group; }
    const cls = "code" + (i === hl ? " hl" : "") + (c.code === cur ? " sel" : "");
    html += `<div class="${cls}" data-i="${i}">${c.code} <small>${c.common}${c.sci && c.sci !== c.family ? " · <i>" + c.sci + "</i>" : ""}</small></div>`;
  });
  $("list").innerHTML = html || '<p class="muted">No code matches.</p>';
  const el = $("list").querySelector(".hl"); if (el && scroll) el.scrollIntoView({block: "nearest"});
  renderRefs(shown[hl]);
}
function renderRefs(c) {
  if (!c) { $("refhead").innerHTML = ""; $("refs").innerHTML = ""; return; }
  let figs = (D.refs[c.code] || []).map(r => [r, c.common]);
  for (const rc of c.related) { const r = (D.refs[rc] || [])[0]; if (r) figs.push([r, byCode[rc].common]); }
  $("refhead").innerHTML = `<strong>${c.common}</strong> ${c.sci ? "<i>" + c.sci + "</i>" : ""}` +
    (figs.length ? "" : '<p class="muted">No reference photos for this code.</p>') +
    (c.related.length ? '<p class="muted">Family-level code: one photo of each related species on the list is shown.</p>' : "");
  $("refs").innerHTML = figs.map(([r, name]) =>
    `<figure><img src="${r.img}" alt=""><figcaption>${name}. ${r.credit}</figcaption></figure>`).join("");
}
function assign(c) {
  if (!c) return;
  const e = entry(); e.code = c.code;
  const r = document.querySelector("input[name=conf]:checked"); e.confidence = r ? r.value : e.confidence;
  e.notes = $("notes").value; save();
  if (idx < D.crops.length - 1) go(idx + 1); else { go(idx); alert("That was the last crop. Download the CSV when you are ready."); }
}
function setConf(v) { entry().confidence = v; save(); document.querySelectorAll("input[name=conf]").forEach(r => r.checked = r.value === v); }

$("search").addEventListener("input", () => { hl = 0; renderList(); });
$("list").addEventListener("mousemove", ev => { const d = ev.target.closest(".code"); if (d && +d.dataset.i !== hl) { hl = +d.dataset.i; renderList(false); } });
$("list").addEventListener("click", ev => { const d = ev.target.closest(".code"); if (d) assign(shown[+d.dataset.i]); });
$("notes").addEventListener("input", () => { entry().notes = $("notes").value; save(); });
document.querySelectorAll("input[name=conf]").forEach(r => r.addEventListener("change", () => { setConf(r.value); $("search").focus(); }));
$("prev").onclick = () => go(idx - 1);
$("next").onclick = () => go(idx + 1);
$("rater").value = rater;
$("rater").addEventListener("change", () => {
  addTime(); save();
  const before = labels;
  rater = $("rater").value.trim(); localStorage.setItem("tdm_rater", rater);
  load();
  if (Object.keys(labels).length === 0) { labels = before; save(); }  // keep work done before naming
  go(idx);
});
document.addEventListener("keydown", ev => {
  if (ev.target === $("notes") || ev.target === $("rater")) { if (ev.key === "Escape") $("search").focus(); return; }
  const k = ev.key;
  if (k === "1" || k === "2" || k === "3") { setConf({"1": "high", "2": "medium", "3": "low"}[k]); ev.preventDefault(); }
  else if (k === "[") { go(idx - 1); ev.preventDefault(); }
  else if (k === "]") { go(idx + 1); ev.preventDefault(); }
  else if (k === "ArrowDown") { hl = Math.min(shown.length - 1, hl + 1); renderList(); ev.preventDefault(); }
  else if (k === "ArrowUp") { hl = Math.max(0, hl - 1); renderList(); ev.preventDefault(); }
  else if (k === "Enter") { assign(shown[hl]); ev.preventDefault(); }
  else if (k === "Escape") { $("search").value = ""; hl = 0; renderList(); $("overlay").style.display = "none"; }
});
$("refs").addEventListener("click", ev => { if (ev.target.tagName === "IMG") { $("big").src = ev.target.src; $("overlay").style.display = "flex"; } });
$("crop").addEventListener("click", () => { $("big").src = $("crop").src; $("overlay").style.display = "flex"; });
$("overlay").onclick = () => { $("overlay").style.display = "none"; $("search").focus(); };

function csvCell(v) { v = String(v ?? ""); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
$("export").onclick = () => {
  addTime(); save();
  if (!rater) { alert("Enter your name first."); $("rater").focus(); return; }
  const rows = [["crop_id", "expert_code", "confidence", "notes", "rater", "seconds"]];
  for (const c of D.crops) { const e = labels[c.id] || {}; rows.push([c.id, e.code || "", e.confidence || "", e.notes || "", rater, Math.round(e.seconds || 0)]); }
  const blob = new Blob([rows.map(r => r.map(csvCell).join(",")).join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `expert_labels_${rater.replace(/\W+/g, "_")}.csv`; a.click();
};
function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) { if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; } else if (ch === '"') q = false; else cell += ch; }
    else if (ch === '"') q = true; else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; } else if (ch !== "\r") cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}
$("importer").addEventListener("change", async ev => {
  const f = ev.target.files[0]; if (!f) return;
  const rows = parseCsv(await f.text()); const h = rows.shift();
  const col = n => h.indexOf(n);
  let n = 0;
  for (const r of rows) {
    const id = r[col("crop_id")]; if (!id || !D.crops.some(c => c.id === id)) continue;
    labels[id] = {code: r[col("expert_code")] || "", confidence: r[col("confidence")] || "",
                  notes: r[col("notes")] || "", seconds: +(r[col("seconds")] || 0)}; n++;
  }
  save(); go(idx); alert(`Restored ${n} labels.`);
});

load();
if (!rater) setTimeout(() => $("rater").focus(), 0);
go(0);
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
