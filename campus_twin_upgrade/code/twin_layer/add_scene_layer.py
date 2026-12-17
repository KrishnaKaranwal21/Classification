"""Add the street-photo classification (scene_classification.geojson from merge_results.py)
to the IITR campus twin page as its own layer.

What it adds to the page:
  * a "Street classification" box in the side panel: show / hide the photo spots and pick
    what colours them (roadside trees, street lamps, greenery, sky)
  * one marker per 360 photo spot; hover for the counts, click to open the classified 360
    picture in the page's own 360 viewer, with the counts, class shares and tree list
  * on the 15 tree spots that already have a field photo, a button to switch between the
    plain photo and the classified one

The page is changed in a few marked places only, and the script stops if any of them is not
found (for example after the twin page is rebuilt with different code).

Usage:
  python add_scene_layer.py --twin IITR_campus_twin.html --scenes scene_classification.geojson
                            --out IITR_campus_twin_classified.html [--embed --embed-width 3072]
Without --embed the page loads the pictures from the folder next to it (classified_pano paths).
"""
import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

PANEL = """
  <div class="row" id="scenebox"><b>Street classification</b>
    <label><input type="checkbox" id="scenes" checked> 360° photo spots, classified</label>
    <select id="smode">
      <option value="trees">Colour by roadside trees counted</option>
      <option value="lamps">Colour by street lamps counted</option>
      <option value="green">Colour by greenery in view</option>
      <option value="sky">Colour by sky in view</option>
    </select>
    <div class="key" id="scenekey"></div>
  </div>
"""

JS_HELPERS = r"""
// ---- street classification: 360 photo spots classified pixel by pixel (scene_classifier, add_scene_layer.py)
const SCENES = DATA.scenes ? DATA.scenes.features : [];
const SMODE = {
  trees:{get:p => p.counts.roadside_trees, max:20, lo:[237,248,233], hi:[0,90,50], unit:' trees'},
  lamps:{get:p => p.counts.street_lamps, max:6, lo:[255,247,188], hi:[204,76,2], unit:' lamps'},
  green:{get:p => p.greenery_pct, max:60, lo:[247,252,245], hi:[35,139,69], unit:'%'},
  sky:{get:p => p.sky_pct, max:60, lo:[240,246,255], hi:[33,102,172], unit:'%'}};
const sceneColour = f => { const m = SMODE[$('smode').value], t = Math.max(0, Math.min(1, m.get(f.properties) / m.max));
  return m.lo.map((c, i) => Math.round(c + t * (m.hi[i] - c))); };
const sceneKey = () => { if (!SCENES.length) { $('scenekey').innerHTML = 'No classified photos loaded.'; return; }
  const m = SMODE[$('smode').value], g = `linear-gradient(90deg,${css(m.lo)},${css(m.hi)})`;
  $('scenekey').innerHTML = `<span class="sw" style="width:60px;background:${g}"></span>0 to ${m.max}${m.unit}<br>` +
    `${SCENES.length} photo spots. Counts are per photo; neighbouring photos overlap, so they can't be added up. ` +
    `Spots without a tree number are placed from the photo's road and time, within about 10 to 20 m.`; };
const SCLS = ['road','footpath','building','wall','grass','bush / plant','earth / soil','vehicle','person'];
const sceneTip = p => `<b>360° photo ${p.scene}</b><br>${p.spot[0].toUpperCase() + p.spot.slice(1)} on section ${p.section}, ${when(p.taken)}` +
  `<br>Roadside trees counted: <b>${p.counts.roadside_trees}</b> (${p.counts.far_trees} far ones not counted)` +
  `<br>Street lamps ${p.counts.street_lamps} · road signs ${p.counts.road_signs}` + (p.counts.traffic_cones ? ` · cones ${p.counts.traffic_cones}` : '') +
  `<br>Greenery ${p.greenery_pct}% · sky ${p.sky_pct}% of the view<br><i>Click to open the classified 360° view</i>`;
const shotFor = p => p.location && p.location.tree_id && SHOTS.find(f => f.properties.tree_id === p.location.tree_id);
function openScene(p) {
  const c = p.counts, a = p.class_pct, pct = v => v == null ? 0 : v >= 1 ? Math.round(v) : Math.round(v * 10) / 10;
  const counted = p.trees.filter(t => t.counted), shot = shotFor(p);
  $('phead').innerHTML = `<b>360° photo ${p.scene}</b> · ${p.spot} on section ${p.section} · taken ${when(p.taken)}` +
    `<div class="small"><b>Roadside trees counted: ${c.roadside_trees}</b>${c.roadside_palms ? ` (${c.roadside_palms} palms)` : ''}. ` +
    `Not counted: ${c.far_trees} far, ${c.offroad_trees_or_shrubs} off the road or shrubs. <b>Street lamps: ${c.street_lamps}</b> (tall roadside ones only) · road signs ${c.road_signs}` +
    (c.traffic_cones ? ` · traffic cones ${c.traffic_cones}` : '') + '.' +
    `<br>Share of everything around the camera: greenery ${p.greenery_pct}%, sky ${p.sky_pct}%, ` +
    SCLS.filter(k => a[k] >= 0.5).map(k => `${k} ${pct(a[k])}%`).join(', ') + '.' +
    `<br>Twin check: the satellite tree model has ${p.twin_check.twin_trees_within_25m} trees within 25 m of this spot; OpenStreetMap has ${p.twin_check.osm_lamps_within_30m} street lamps within 30 m.` +
    `<br>Placed on the map ${p.location.method}${p.location.uncertainty_m ? `, within about ${p.location.uncertainty_m} m` : ''} (the camera records no GPS or compass).` +
    ` Counts are for this photo alone. In the picture: numbered outlines are counted trees, dashed grey ones are far trees, cyan is street lamps.` +
    (counted.length ? `<details><summary>Counted trees</summary>` + counted.map(t => `${t.id} ${t.type}` +
      (t.road_edge_dist_m != null ? `, about ${Math.round(t.road_edge_dist_m)} m away` : '') + (t.height_m != null ? `, about ${Math.round(t.height_m)} m tall` : '')).join('<br>') + `</details>` : '') +
    (shot ? `<button id="sswap" style="margin-top:4px;font:inherit">Show the plain photo</button>` : '') + `</div>`;
  $('pup').style.display = 'none'; $('pshot').style.display = 'none';
  $('photo').style.display = 'flex'; showPano(p.classified_pano);
  if (shot) { let plain = false; $('sswap').onclick = () => { plain = !plain; showPano(plain ? shot.properties.pano : p.classified_pano);
    $('sswap').textContent = plain ? 'Show the classified view' : 'Show the plain photo'; }; }
}
"""

LAYER = ("  ui('scenes') && SCENES.length && new deck.ScatterplotLayer({id:'scenes', data:SCENES, pickable:true, radiusUnits:'pixels', getRadius:8, "
         "stroked:true, lineWidthMinPixels:2,\n    getLineColor:[25,25,25], getFillColor:sceneColour, updateTriggers:{getFillColor:$('smode').value}, "
         "getPosition:f => [...f.geometry.coordinates, 1.5], parameters:{depthCompare:'always'}}),\n")


def sub(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"twin page has changed: expected {count} of {old[:70]!r}, found {n}")
    return s.replace(old, new)


def data_uri(path, width, quality):
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, width // 2), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", action="store_true", help="write the pictures into the page (one file)")
    ap.add_argument("--embed-width", type=int, default=3072)
    ap.add_argument("--embed-quality", type=int, default=72)
    args = ap.parse_args()

    s = Path(args.twin).read_text(encoding="utf-8")
    if 'id="scenebox"' in s:
        raise SystemExit("this page already has the street classification layer")
    fc = json.loads(Path(args.scenes).read_text())
    base = Path(args.scenes).parent
    for f in fc["features"]:
        p = f["properties"]
        if args.embed and p.get("classified_pano"):
            p["classified_pano"] = data_uri(base / p["classified_pano"], args.embed_width, args.embed_quality)

    # 1. side panel
    s = sub(s, '  <div class="row"><b>Other layers</b>', PANEL + '\n  <div class="row"><b>Other layers</b>')
    # 2. data, right after the twin's own DATA
    i = s.index("const DATA = ") + len("const DATA = ")
    _, end = json.JSONDecoder().raw_decode(s, i)
    end = s.index(";", end) + 1
    s = s[:end] + "\nDATA.scenes = " + json.dumps(fc, ensure_ascii=False, separators=(",", ":")) + ";" + s[end:]
    # 3. map layer, drawn just before the field-photo markers
    s = sub(s, "  ui('shots') && new deck.ScatterplotLayer(", LAYER + "  ui('shots') && new deck.ScatterplotLayer(")
    # 4. helpers, after the field-photo list they use
    anchor = "const SHOTS = DATA.trees.features.filter(f => f.properties.shot || f.properties.pano);"
    s = sub(s, anchor, anchor + "\n" + JS_HELPERS)
    # 5. tooltip and click
    s = sub(s, "const describe = p =>\n  p.bid ?", "const describe = p =>\n  p.scene ? sceneTip(p) : p.bid ?")
    s = sub(s, "if (p && (p.shot || p.pano)) openPhoto(p);",
            "if (p && p.scene) openScene(p); else if (p && (p.shot || p.pano)) openPhoto(p);")
    # 6. controls
    s = sub(s, "'names','chk','shots'].forEach(id => $(id).onchange = redraw);",
            "'names','chk','shots','scenes'].forEach(id => $(id).onchange = redraw);\n"
            "$('smode').onchange = () => { sceneKey(); redraw(); };\nsceneKey();")
    Path(args.out).write_text(s, encoding="utf-8")
    print(f"wrote {args.out} ({len(s) / 1e6:.1f} MB, {len(fc['features'])} photo spots, "
          f"pictures {'in the page' if args.embed else 'linked from ' + str(base)})")


if __name__ == "__main__":
    main()
