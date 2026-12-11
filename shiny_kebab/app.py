# -*- coding: utf-8 -*-
"""
SAE 5.EMS.01 - Implantation des kebabs dans l'agglomeration toulousaine

Application Shiny (Python) : une page par grande partie du rapport + une carte pour tester un emplacement.
Lancer :   python app.py          (ou :  python -m shiny run app.py)  puis http://127.0.0.1:8000
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr
from shiny import App, reactive, render, ui
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})


def _trouver_dossier():
    try:
        return Path(__file__).resolve().parent
    except NameError:  # lance depuis une console (RStudio, Spyder...)
        pass
    cand = [Path.cwd(), Path.cwd() / "shiny_kebab"]
    for base in (Path.home() / "Downloads", Path.home() / "Desktop", Path.home() / "Documents", Path.home()):
        cand += [base / "shiny_kebab", base / "shiny_kebab" / "shiny_kebab"]
    for c in cand:
        if (c / "donnees").is_dir():
            return c
    raise FileNotFoundError("Dossier 'donnees' introuvable. Ouvre un Terminal, fais cd vers le dossier "
                            "shiny_kebab puis : python app.py")


DOSSIER = _trouver_dossier()
D = DOSSIER / "donnees"
ORANGE, ROUGE, GRIS = "#d9480f", "#a61e1e", "#6b7280"
CAPITOLE = (1.4442, 43.6045)
VAR_NOMS = {"fastfood": "Fast-food", "restaurant": "Restaurant", "residence_etudiante": "Résidence étudiante",
            "magasin": "Magasin (vêtements...)", "cinema": "Cinéma", "centre_commercial": "Centre commercial",
            "lycee": "Lycée", "universite": "Université", "boite_de_nuit": "Boîte de nuit"}

# ==================================================================================================
# 1. DONNEES
# ==================================================================================================
T_WGS_L93 = Transformer.from_crs(4326, 2154, always_xy=True)
T_WGS_ETRS = Transformer.from_crs(4326, 3035, always_xy=True)
T_ETRS_WGS = Transformer.from_crs(3035, 4326, always_xy=True)

K = pd.read_csv(D / "kebabs.csv")
K["Note"] = pd.to_numeric(K["Note"], errors="coerce")
K["cp"] = K["Addresse"].str.extract(r"(\d{5})")[0]
K["ville"] = K["Addresse"].str.extract(r"\d{5}\s+([^,]+)$")[0].str.strip().str.title()
K["toulouse"] = K["Addresse"].str.contains("0 Toulouse", case=False)
K["avec_avis"] = K["Avis"] > 0

C = pd.read_csv(D / "carreaux.csv")
C["cx"], C["cy"] = C["x"] + 100, C["y"] + 100
C["pop"] = C["ind"]
C["densite_kebabs_km2"] = C["nb_kebabs"] / 0.04
C["taux_pauv"] = C["men_pauv"] / C["men"].replace(0, np.nan) * 100
C["taux_log_soc"] = C["log_soc"] / C["men"].replace(0, np.nan) * 100
_AGES = [2, 5, 8, 14, 21, 32, 47, 60, 72, 85]
_COLS_AGE = ["ind_0_3", "ind_4_5", "ind_6_10", "ind_11_17", "ind_18_24", "ind_25_39", "ind_40_54",
             "ind_55_64", "ind_65_79", "ind_80p"]
_A = C[_COLS_AGE].fillna(0).to_numpy()
_tot = _A.sum(axis=1)
_idx = (_A.cumsum(axis=1) >= _tot[:, None] / 2).argmax(axis=1)
C["age_median"] = np.where(_tot > 0, np.array(_AGES)[_idx], np.nan)
C["id_index"] = range(len(C))
IDX_CARREAU = dict(zip(C["idcar_200m"], C["id_index"]))

# coins des carreaux en lat/lon (pour dessiner la grille)
_xs = np.stack([C.x, C.x + 200, C.x + 200, C.x], axis=1)
_ys = np.stack([C.y, C.y, C.y + 200, C.y + 200], axis=1)
_lon, _lat = T_ETRS_WGS.transform(_xs.ravel(), _ys.ravel())
ANNEAUX = [[[round(float(a), 6), round(float(b), 6)] for a, b in zip(la, lo)]
           for la, lo in zip(_lat.reshape(-1, 4), _lon.reshape(-1, 4))]

TR = pd.read_csv(D / "transport.csv")
POIS = pd.read_csv(D / "pois.csv")
ZONES = json.load(open(D / "zones.json"))
REF_TOP = pd.read_csv(D / "meilleurs_emplacements_rapport.csv")

# --- distances (en metres) ------------------------------------------------------------------------
xy_k_l93 = np.c_[T_WGS_L93.transform(K["lon"].to_numpy(), K["lat"].to_numpy())]
xy_k_etrs = np.c_[T_WGS_ETRS.transform(K["lon"].to_numpy(), K["lat"].to_numpy())]
_t_dist, _t_idx = cKDTree(xy_k_etrs).query(C[["cx", "cy"]].to_numpy())
C["dist_kebab_proche"] = _t_dist.round()
C["nom_kebab_proche"] = K["Nom"].to_numpy()[_t_idx]
C["nb_kebabs_500m"] = [len(v) for v in cKDTree(xy_k_etrs).query_ball_point(C[["cx", "cy"]].to_numpy(), 500)]

ENSEMBLES_STATIONS = {
    "Métro seulement (37 stations)": ["metro"],
    "Métro + tramway": ["metro", "tram"],
    "Métro + tramway + gares SNCF": ["metro", "tram", "gare"],
}


def _dist_station(types, xy_l93):
    st = TR[TR["type"].isin(types)]
    pts = np.c_[T_WGS_L93.transform(st["lon"].to_numpy(), st["lat"].to_numpy())]
    d, i = cKDTree(pts).query(xy_l93)
    return d, st["nom"].to_numpy()[i]


for _nom, _types in ENSEMBLES_STATIONS.items():
    d, n = _dist_station(_types, xy_k_l93)
    K["dist_" + _types[-1] + str(len(_types))], K["st_" + _types[-1] + str(len(_types))] = d, n
# metro pour les carreaux (score multicritere)
_xy_c_l93 = np.c_[T_WGS_L93.transform(C["lon_c"].to_numpy(), C["lat_c"].to_numpy())]
C["dist_metro"], C["metro_proche"] = _dist_station(["metro"], _xy_c_l93)
C["dist_metro"] = C["dist_metro"].round()

# ==================================================================================================
# 2. MODELE (regression logistique : memes 3 specifications que le rapport)
# ==================================================================================================
Y = C["kebab"].to_numpy()
BLOCS = (np.floor(C["cx"] / 1500).astype(int).astype(str) + "_" + np.floor(C["cy"] / 1500).astype(int).astype(str)).to_numpy()
X_A = pd.DataFrame({nom: np.log1p(C[f"dist_{cle}"]) for cle, nom in VAR_NOMS.items()})
X_A["Habitants du carreau (log)"] = np.log1p(C["ind"])
X_B = X_A.copy()
X_B["Distance au Capitole"] = np.log1p(C["dist_capitole"])
X_C = X_B.copy()
X_C["Zone de rencontre (rue piétonne)"] = np.log1p(C["dist_zone_rencontre"])
SPECS = {"A : distances seulement": X_A, "B : + distance au Capitole": X_B, "C : + zones de rencontre (complet)": X_C}


def _proba_cv(Xs, spatiale):
    plis = GroupKFold(n_splits=5).split(Xs, Y, groups=BLOCS) if spatiale else \
        StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xs, Y)
    p = np.zeros(len(Y))
    for entr, test in plis:
        p[test] = LogisticRegression(max_iter=1000).fit(Xs[entr], Y[entr]).predict_proba(Xs[test])[:, 1]
    return p


MODELES = {}
for _nom, _X in SPECS.items():
    _Xs = StandardScaler().fit_transform(_X)
    _m = LogisticRegression(max_iter=1000).fit(_Xs, Y)
    _pc, _ps = _proba_cv(_Xs, False), _proba_cv(_Xs, True)
    MODELES[_nom] = {
        "coef": pd.DataFrame({"variable": _X.columns, "coefficient": _m.coef_[0],
                              "odds_ratio": np.exp(_m.coef_[0])}).sort_values("coefficient"),
        "proba": {"classique": _pc, "spatiale": _ps},
        "auc": {"classique": roc_auc_score(Y, _pc), "spatiale": roc_auc_score(Y, _ps)}}
SPEC_C = list(SPECS)[2]
C["proba_kebab"] = MODELES[SPEC_C]["proba"]["spatiale"]
C["rang_proba"] = C["proba_kebab"].rank(ascending=False, method="min").astype(int)


def percent_rank(s):
    return (s.rank(method="min", na_option="keep") - 1) / (s.notna().sum() - 1)


def score_multicritere(w):
    """Score sur 100 comme dans le rapport (code R) ; w = poids (population, concurrence, station, pauvrete, age)."""
    w = np.array(w, dtype=float)
    w = w / w.sum()
    return (percent_rank(C["pop"]) * w[0] + (1 - percent_rank(C["densite_kebabs_km2"])) * w[1] +
            (1 - percent_rank(C["dist_metro"])) * w[2] + percent_rank(C["taux_pauv"]) * w[3] +
            (1 - percent_rank(C["age_median"])) * w[4]) * 100


C["score_r"] = score_multicritere([30, 25, 25, 10, 10])
print(f"[kebab] {len(K)} kebabs | {len(C)} carreaux | {int(C.kebab.sum())} avec kebab | "
      + " | ".join(f"AUC {n[:1]} {m['auc']['classique']:.2f}/{m['auc']['spatiale']:.2f}" for n, m in MODELES.items()))

# Tableau 3 du rapport (reference)
RAPPORT_T3 = pd.DataFrame({"Tranche": ["0 - 250 m", "250 - 500 m", "500 - 750 m", "750 - 1000 m", "Plus de 1000 m"],
                           "Nb kebabs": [19, 11, 9, 3, 1], "Total avis": [125, 35, 165, 4, 1],
                           "Note moyenne": [4.04, 3.96, 4.90, 3.67, 4.30],
                           "Note pondérée": [4.51, 4.43, 5.39, 3.68, 4.30]})
RAPPORT_SPEARMAN = {"pop": 0.1601, "taux_pauv": 0.1146, "age_median": -0.0954, "taux_log_soc": -0.0092}

# ==================================================================================================
# 3. OUTILS D'AFFICHAGE
# ==================================================================================================


def fr(x, n=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def html_plotly(fig, hauteur=480):
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=hauteur - 10,
                      font=dict(family="Arial, sans-serif"), plot_bgcolor="#fff")
    page = fig.to_html(full_html=True, include_plotlyjs="cdn", config={"displaylogo": False})
    return ui.tags.iframe(srcdoc=page, style=f"width:100%;height:{hauteur}px;border:0;")


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def carte_chiffre(val, lib, bleu=False):
    return ui.div(ui.div(val, class_="val"), ui.div(lib, class_="lib"), class_="carte-chiffre" + (" bleu" if bleu else ""))


def note(txt, attention=False):
    return ui.div(txt, class_="attention" if attention else "note")


PAGE_CARTE = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{margin:0;height:100%;font-family:Arial,sans-serif}#c{position:absolute;inset:0}
.panneau{background:#fff;padding:8px 11px;border-radius:6px;box-shadow:0 1px 5px rgba(0,0,0,.3);font-size:12px;max-width:250px;line-height:1.5}
.panneau h1{font-size:13px;margin:0 0 4px}.case{display:inline-block;width:14px;height:11px;margin-right:6px;border:1px solid #888;vertical-align:middle}
.rond{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;border:1px solid #555;vertical-align:middle}
.rang{background:#d6336c;color:#fff;border:2px solid #fff;border-radius:50%;width:22px;height:22px;line-height:18px;text-align:center;font-weight:bold;font-size:11px;box-shadow:0 0 3px #000}
</style></head><body><div id="c"></div><script>
const COUCHES=__COUCHES__, CENTRE=__CENTRE__, ZOOM=__ZOOM__, LEG=__LEG__, CLIC=__CLIC__;
const fonds={
 "Plan IGN":L.tileLayer("https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&TILEMATRIXSET=PM&FORMAT=image/png&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}",{maxZoom:19,opacity:.7,attribution:"Plan IGN"}),
 "Esri WorldTopoMap":L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",{maxZoom:19,attribution:"Esri"}),
 "OpenStreetMap":L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:19,attribution:"© OpenStreetMap"})};
const carte=L.map("c",{preferCanvas:true}).setView(CENTRE,ZOOM);
fonds["Plan IGN"].addTo(carte);
const sup={};
COUCHES.forEach(c=>{
 const g=L.layerGroup();
 if(c.type==="pts"){c.data.forEach(p=>{const m=L.circleMarker([p[0],p[1]],{radius:p[2],weight:1,color:c.contour||"#fff",fillColor:p[3],fillOpacity:.92});
   if(p[4])m.bindTooltip(p[4],{sticky:true});m.addTo(g);});}
 else if(c.type==="polys"){c.data.forEach(p=>{const m=L.polygon(p[0],{weight:.3,color:"#777",fillColor:p[1],fillOpacity:p[2]});
   if(p[3])m.bindTooltip(p[3],{sticky:true});m.addTo(g);});}
 else if(c.type==="lines"){c.data.forEach(l=>L.polyline(l,{weight:c.poids||2,color:c.couleur,opacity:.8}).addTo(g));}
 else if(c.type==="num"){c.data.forEach(p=>{const m=L.marker([p[0],p[1]],{icon:L.divIcon({className:"",html:"<div class='rang'>"+p[2]+"</div>",iconSize:[22,22]})});
   if(p[3])m.bindPopup(p[3]);m.addTo(g);});}
 if(c.visible!==false)g.addTo(carte);
 sup[c.nom]=g;});
L.control.layers(fonds,sup,{collapsed:true,position:"topleft"}).addTo(carte);
if(LEG){const lg=L.control({position:"topright"});lg.onAdd=function(){const d=L.DomUtil.create("div","panneau");d.innerHTML=LEG;return d;};lg.addTo(carte);}
if(CLIC){let mk=null;carte.on("click",e=>{if(mk)carte.removeLayer(mk);mk=L.marker(e.latlng).addTo(carte);
  try{parent.Shiny.setInputValue("clic_carte",{lat:e.latlng.lat,lon:e.latlng.lng,t:Date.now()},{priority:"event"});}catch(err){}});}
</script></body></html>"""


def carte_html(couches, centre=(43.6045, 1.444), zoom=12, hauteur=640, legende="", clic=False):
    page = (PAGE_CARTE.replace("__COUCHES__", json.dumps(couches, ensure_ascii=False, separators=(",", ":")))
            .replace("__CENTRE__", json.dumps(list(centre))).replace("__ZOOM__", str(zoom))
            .replace("__LEG__", json.dumps(legende, ensure_ascii=False)).replace("__CLIC__", "true" if clic else "false"))
    return ui.tags.iframe(srcdoc=page, style=f"width:100%;height:{hauteur}px;border:1px solid #ddd;border-radius:8px;")


def couleur_note(n, avis):
    if not avis or avis <= 0 or pd.isna(n) or n <= 0:
        return "#9aa0a6"
    return "#c92a2a" if n < 3.5 else "#f08c00" if n < 4.5 else "#82c91e" if n < 5.5 else "#2b8a3e"


LEG_NOTE = ("<h1>Kebabs (note /6)</h1><span class='rond' style='background:#c92a2a'></span>moins de 3,5<br>"
            "<span class='rond' style='background:#f08c00'></span>3,5 à 4,5<br>"
            "<span class='rond' style='background:#82c91e'></span>4,5 à 5,5<br>"
            "<span class='rond' style='background:#2b8a3e'></span>5,5 et plus<br>"
            "<span class='rond' style='background:#9aa0a6'></span>aucun avis")
PAL_SEQ = ["#fff5eb", "#fdbe85", "#fd8d3c", "#d94701", "#7f2704"]
PAL_PROBA = ["#f1f1f1", "#fde725", "#7ad151", "#22a884", "#414487"]


def classes(serie, palette, discret=False, pct=False):
    """Renvoie (couleurs, legende_html) : 5 classes par quantiles (ou valeurs entieres)."""
    v = serie.to_numpy(dtype=float)
    if discret:
        seuils, lib = [1, 2, 3], ["0", "1", "2", "3 et plus"]
        pal = ["#f1f1f1", "#fdbe85", "#fd8d3c", "#a61e1e"]
    else:
        q = np.nanquantile(v, [0.5, 0.75, 0.9, 0.97])
        seuils = list(q)
        pal = palette
        def f(x):
            return fr(100 * x, 1) + " %" if pct else fr(x, 2 if abs(x) < 10 else 0)
        lib = ([f"jusqu'à {f(seuils[0])}"] + [f"{f(seuils[i])} à {f(seuils[i + 1])}" for i in range(len(seuils) - 1)] +
               [f"plus de {f(seuils[-1])}"])
    cols = [pal[int(np.sum(x >= np.array(seuils)))] if not np.isnan(x) else "#cccccc" for x in v]
    leg = "".join(f"<span class='case' style='background:{c}'></span>{l}<br>" for c, l in zip(pal, lib))
    return cols, leg


def fond_kebabs(kdf, rayon_avis=False):
    return [[float(r.lat), float(r.lon), (4 + min(np.sqrt(max(r.Avis, 0)), 8)) if rayon_avis else 6,
             couleur_note(r.Note, r.Avis),
             f"<b>{r.Nom}</b><br>{r.Addresse}<br>Note : {fr(r.Note, 1) if r.Avis > 0 else 'aucun avis'}"
             f"{'/6 (' + str(int(r.Avis)) + ' avis)' if r.Avis > 0 else ''}"] for r in kdf.itertuples()]


def lien_gmaps(lat, lon):
    return f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"


def tableau_html(df, liens=None):
    """Petit tableau HTML (permet des liens cliquables)."""
    th = "".join(f"<th>{c}</th>" for c in df.columns)
    lignes = []
    for i, r in enumerate(df.itertuples(index=False)):
        tds = "".join(f"<td>{v}</td>" for v in r)
        if liens is not None:
            tds += f"<td><a target='_blank' href='{liens[i]}'>Google Maps</a></td>"
        lignes.append(f"<tr>{tds}</tr>")
    if liens is not None:
        th += "<th>Lien</th>"
    return ui.HTML(f"<div style='max-height:430px;overflow:auto'><table class='table table-sm table-striped' "
                   f"style='font-size:13px'><thead><tr>{th}</tr></thead><tbody>{''.join(lignes)}</tbody></table></div>")


def carreau_info(i):
    r = C.iloc[i]
    return (f"Probabilité d'un kebab : <b>{fr(100 * r.proba_kebab, 1)} %</b><br>{'<b>Il y a déjà un kebab</b>' if r.kebab else 'Pas de kebab'}"
            f"<br>Habitants : {fr(r.ind, 0)}<br>Kebab le plus proche : {fr(r.dist_kebab_proche, 0)} m ({r.nom_kebab_proche})"
            f"<br>Station de métro : {fr(r.dist_metro, 0)} m ({r.metro_proche})<br>Score multicritère : {fr(r.score_r, 1)}/100")


CSS = f"""
.navbar {{ background: linear-gradient(90deg, #4a1305, {ORANGE}) !important; }}
.navbar .navbar-brand, .navbar .nav-link {{ color: #fff !important; }}
.navbar .nav-link.active {{ border-bottom: 3px solid #ffd8a8; font-weight: 600; }}
.hero {{ background: linear-gradient(120deg, #4a1305, {ORANGE}); color: #fff; border-radius: 14px; padding: 26px 30px; margin-bottom: 16px; }}
.hero h1 {{ font-size: 27px; margin: 0 0 6px; }} .hero p {{ margin: 0; opacity: .92; }}
.carte-chiffre {{ background: #fff; border: 1px solid #ececf1; border-left: 5px solid {ORANGE}; border-radius: 10px; padding: 12px 16px; height: 100%; }}
.carte-chiffre .val {{ font-size: 25px; font-weight: 700; color: {ORANGE}; line-height: 1.1; }}
.carte-chiffre .lib {{ color: {GRIS}; font-size: 13px; }}
.bleu {{ border-left-color: #1c7ed6 !important; }} .bleu .val {{ color: #1c7ed6 !important; }}
.note {{ background: #fff4e6; border-left: 4px solid {ORANGE}; padding: 10px 14px; border-radius: 6px; font-size: 14px; margin: 8px 0; }}
.attention {{ background: #fff9db; border-left: 4px solid #f08c00; padding: 10px 14px; border-radius: 6px; font-size: 14px; margin: 8px 0; }}
.card-header {{ font-weight: 600; }}
.verdict {{ display: inline-block; padding: 4px 14px; border-radius: 14px; color: #fff; font-weight: 600; }}
"""

# ==================================================================================================
# 4. INTERFACE
# ==================================================================================================
VARS_CARTE = {"pop": "Habitants du carreau", "nb_kebabs": "Nombre de kebabs", "proba_kebab": "Probabilité d'un kebab (modèle)",
              "taux_pauv": "Taux de pauvreté (%)", "age_median": "Âge médian estimé", "taux_log_soc": "Logements sociaux (%)",
              "dist_metro": "Distance à une station de métro (m)", "dist_fastfood": "Distance au fast-food le plus proche (m)",
              "dist_restaurant": "Distance au restaurant le plus proche (m)", "dist_capitole": "Distance au Capitole (m)",
              "score_r": "Score multicritère (/100)"}
VARS_DIST = {f"dist_{c}": n for c, n in VAR_NOMS.items()}
VARS_DIST.update({"dist_zone_rencontre": "Zone de rencontre (rue piétonne)", "dist_capitole": "Capitole"})

page_accueil = ui.nav_panel(
    "Accueil",
    ui.div(ui.h1("Où ouvrir un kebab à Toulouse ?"),
           ui.p("SAÉ 5.EMS.01 · BUT 3 Science des Données · Implantation spatiale des kebabs dans l'agglomération toulousaine"),
           class_="hero"),
    ui.card(
        ui.card_header("Introduction et problématique"),
        ui.p("L'implantation d'un restaurant de kebab repose sur un équilibre territorial subtil : une densité de population "
             "suffisante pour nourrir une clientèle régulière, des flux de passage (étudiants, actifs, noctambules, usagers des "
             "transports en commun), une bonne visibilité urbaine et un niveau de concurrence soutenable."),
        ui.p("Dans un secteur où l'offre peut vite se concentrer sur quelques axes très fréquentés, choisir un emplacement pertinent "
             "suppose de distinguer les zones réellement porteuses des secteurs déjà saturés où la marge de manœuvre d'un nouvel "
             "entrant est réduite. À l'inverse, s'éloigner totalement des axes structurants ou des pôles de vie peut priver "
             "l'établissement de la visibilité et de la fréquentation nécessaires pour installer durablement son activité."),
        ui.p("En parallèle, une idée reçue récurrente associe proximité immédiate d'une gare ou d'une station à une qualité jugée "
             "plus faible ou plus inégale, faute de fidélisation ou par effet de « restauration de transit ». Ce stéréotype mérite "
             "d'être confronté à l'observation empirique, car les notes laissées par les clients reflètent à la fois la fréquence "
             "de passage, le profil des consommateurs, le niveau d'exigence local et le volume d'avis recueillis."),
        ui.p("À partir de données géographiques, socio-démographiques et d'avis clients collectées et croisées sur Toulouse et sa "
             "périphérie, cette étude répond à deux problématiques centrales :")),
    ui.layout_columns(
        ui.card(ui.card_header("Problématique 1"), ui.p(ui.strong("Où implanter un nouveau kebab"),
                                                       " si l'on souhaite investir à Toulouse ou dans sa périphérie ?")),
        ui.card(ui.card_header("Problématique 2"), ui.p(ui.strong("Est-ce que plus un kebab est proche d'une gare, plus il est bon"),
                                                       " (au regard des notes attribuées par les clients) ?")),
        col_widths=[6, 6]),
    ui.card(
        ui.card_header("Déroulé de l'étude"),
        ui.p("Le périmètre est Toulouse Métropole, découpé selon le carroyage Insee de 200 m × 200 m (0,04 km²). "
             "L'étude présente successivement :"),
        ui.tags.ul(
            ui.tags.li("les données et leurs limites (page 1) ;"),
            ui.tags.li("la répartition brute des points sur le territoire (page 2) ;"),
            ui.tags.li("le carroyage socio-démographique (pages 3 et 5) ;"),
            ui.tags.li("la question des gares et des notes (page 4) ;"),
            ui.tags.li("les distances aux équipements et le modèle statistique (pages 6 et 7) ;"),
            ui.tags.li("les recommandations d'implantation (page 8), puis un outil pour tester n'importe quel emplacement (page 9).")),
    ),
    ui.p("Groupe : VINAZZA Timothée, MARTIN-BALAS Mélodie, MOUBAMBA MOUBAMBA Frann · Enseignant : PINEL Sébastien",
         style=f"color:{GRIS};font-size:13px"),
)

page_donnees = ui.nav_panel(
    "1 · Données",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_radio_buttons("do_zone", "Zone", {"toul": "Toulouse intra-muros", "tout": "Toutes les communes"}),
            ui.input_checkbox("do_avis", "Seulement ceux qui ont des avis", False),
            ui.input_slider("do_note", "Note (sur 6)", 0, 6, (0, 6), step=0.1),
            ui.hr(),
            ui.p("Source : kebab-frites.com (scraping), géocodage BAN. Dans le rapport, 50 établissements sur 105 n'ont aucun avis (note 0).",
                 style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.output_ui("do_kpi"),
        ui.layout_columns(
            ui.card(ui.card_header("Notes des clients"), ui.output_plot("do_hist", height="340px")),
            ui.card(ui.card_header("Où sont-ils ? (code postal)"), ui.output_plot("do_cp", height="340px")),
            col_widths=[6, 6]),
        ui.card(ui.card_header("Liste des kebabs"), ui.output_data_frame("do_table")),
    ))

page_brute = ui.nav_panel(
    "2 · Carte brute",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_slider("br_note", "Note minimale (kebabs avec avis)", 0, 6, 0, step=0.5),
            ui.input_checkbox("br_rayon", "Taille selon le nombre d'avis", False),
            ui.input_checkbox("br_sans_avis", "Afficher ceux sans avis", True),
            ui.hr(),
            ui.p("Le bouton en haut à gauche de la carte permet d'afficher les POI (fast-foods, restaurants, résidences "
                 "étudiantes...) et les zones de rencontre.", style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.output_ui("br_carte"),
        note("Premiers constats du rapport : concentration dans le centre historique (31000), alignement sur les lignes A et B du "
             "métro et autour de Matabiau, périphérie polarisée (Colomiers, Blagnac, Aucamville, Saint-Orens)."),
    ))

page_carroyage = ui.nav_panel(
    "3 · Carroyage",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("ca_var", "Variable à colorier", {k: v for k, v in VARS_CARTE.items() if k not in ("proba_kebab", "score_r")}, selected="pop"),
            ui.input_checkbox("ca_keb", "Afficher les kebabs", True),
            ui.hr(),
            ui.p("Chaque carré = un carreau Insee de 200 m × 200 m (0,04 km²). Couleurs par classes (50 %, 75 %, 90 % et 97 % des carreaux). "
                 "Passe la souris sur un carreau pour le détail.", style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.output_ui("ca_carte"),
        ui.output_ui("ca_note"),
    ))

page_gares = ui.nav_panel(
    "4 · Gares et notes",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_radio_buttons("ga_ref", "Points de référence", list(ENSEMBLES_STATIONS), selected=list(ENSEMBLES_STATIONS)[0]),
            ui.input_select("ga_pas", "Largeur des tranches", {"250": "250 m (rapport)", "200": "200 m", "300": "300 m", "150": "150 m"}),
            ui.input_checkbox("ga_avis", "Seulement les kebabs avec avis (rapport)", True),
            ui.hr(),
            ui.p("Kebabs de Toulouse intra-muros. Note pondérée = moyenne des notes pondérées par le nombre d'avis.",
                 style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.output_ui("ga_kpi"),
        ui.layout_columns(
            ui.card(ui.card_header("Note moyenne selon la distance"), ui.output_ui("ga_barres")),
            ui.card(ui.card_header("Chaque kebab : distance et note"), ui.output_ui("ga_nuage")),
            col_widths=[6, 6]),
        ui.layout_columns(
            ui.card(ui.card_header("Résultat recalculé"), ui.output_data_frame("ga_table")),
            ui.card(ui.card_header("Tableau 3 du rapport (pour comparer)"), ui.output_data_frame("ga_rapport")),
            col_widths=[6, 6]),
        ui.output_ui("ga_note"),
    ))

page_socio = ui.nav_panel(
    "5 · Socio-démo",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("so_var", "Variable pour le graphique",
                            {"pop": "Densité de population", "taux_pauv": "Taux de pauvreté",
                             "age_median": "Âge médian", "taux_log_soc": "Logements sociaux"}),
            ui.input_checkbox("so_log", "Échelle logarithmique", False),
            ui.hr(),
            ui.p("1 924 carreaux de la commune de Toulouse (code 31555). Test de corrélation de Spearman entre la densité de kebabs "
                 "et chaque variable, avec correction de Benjamini-Hochberg.", style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.card(ui.card_header("Corrélations de Spearman (densité de kebabs)"), ui.output_data_frame("so_table")),
        ui.card(ui.card_header("Carreaux avec et sans kebab"), ui.output_ui("so_box")),
        ui.output_ui("so_note"),
    ))

page_distances = ui.nav_panel(
    "6 · Avec / sans",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("di_var", "Boîte à moustaches : distance à ...", VARS_DIST, selected="dist_fastfood"),
            ui.input_checkbox("di_log", "Échelle logarithmique", False),
            ui.hr(),
            ui.input_checkbox_group("di_vars", "Variables du nuage de points (3 à 5)", VARS_DIST,
                                    selected=["dist_fastfood", "dist_universite", "dist_zone_rencontre", "dist_capitole"]),
            ui.hr(),
            ui.p("Distance du centre du carreau à l'équipement le plus proche. Test de Mann-Whitney : les carreaux avec kebab "
                 "sont-ils plus près ?", style=f"font-size:12px;color:{GRIS}"), width=290),
        ui.card(ui.card_header("Nuage de points et histogrammes (diagonale = dispersion)"), ui.output_plot("di_pair", height="800px")),
        ui.card(ui.card_header("Toutes les distances : avec kebab / sans kebab"), ui.output_data_frame("di_table")),
        ui.card(ui.card_header("Boîte à moustaches de la variable choisie"), ui.output_ui("di_box")),
        note("Les carreaux avec un kebab sont systématiquement plus près de tous ces pôles : cela reflète en grande partie la "
             "polarisation vers le cœur urbain (le Capitole en est le meilleur résumé)."),
    ))

page_modele = ui.nav_panel(
    "7 · Modèle",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("mo_spec", "Spécification", list(SPECS), selected=SPEC_C),
            ui.input_radio_buttons("mo_cv", "Validation", {"spatiale": "Spatiale (blocs de 1,5 km)", "classique": "Classique (au hasard)"}),
            ui.input_slider("mo_seuil", "Seuil de décision", 0.01, 0.9, 0.5, step=0.01),
            ui.input_action_button("mo_prev", "Seuil = part réelle de carreaux avec kebab", class_="btn-sm btn-outline-secondary"),
            ui.hr(),
            ui.p("Régression logistique : y = 1 si le carreau contient un kebab. Variables en log(1 + distance), centrées-réduites.",
                 style=f"font-size:12px;color:{GRIS}"), width=300),
        ui.output_ui("mo_kpi"),
        ui.layout_columns(
            ui.card(ui.card_header("Odds ratio par écart-type"), ui.output_ui("mo_or")),
            ui.card(ui.card_header("Courbes ROC et précision-rappel"), ui.output_ui("mo_roc")),
            col_widths=[6, 6]),
        ui.layout_columns(
            ui.card(ui.card_header("Matrice de confusion (au seuil choisi)"), ui.output_plot("mo_conf", height="340px")),
            ui.card(ui.card_header("Calibration : proba prédite et réalité"), ui.output_data_frame("mo_calib")),
            col_widths=[5, 7]),
        note("Corrélation n'est pas causalité : une forte AUC et des odds ratio marqués traduisent des co-localisations (les kebabs "
             "s'installent là où il y a déjà flux, commerces et densité), pas une relation causale."),
    ))

page_ouvrir = ui.nav_panel(
    "8 · Où ouvrir ?",
    ui.navset_card_tab(
        ui.nav_panel(
            "Modèle probabiliste (Python)",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_slider("ou_hab", "Habitants minimum", 0, 300, 50, step=10),
                    ui.input_slider("ou_dist", "Distance minimale au kebab le plus proche (m)", 0, 600, 200, step=25),
                    ui.input_slider("ou_n", "Nombre de candidats", 5, 60, 30, step=5),
                    ui.hr(),
                    ui.p("Un candidat est un carreau sans kebab qui ressemble (par ses distances) aux carreaux qui en ont, "
                         "avec une probabilité calculée hors échantillon.", style=f"font-size:12px;color:{GRIS}"), width=300),
                ui.output_ui("ou_carte"),
                ui.output_ui("ou_table"),
            )),
        ui.nav_panel(
            "Score multicritère (R)",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_slider("sc_pop", "Densité de population", 0, 100, 30, step=5),
                    ui.input_slider("sc_conc", "Peu de kebabs autour", 0, 100, 25, step=5),
                    ui.input_slider("sc_met", "Proximité d'une station", 0, 100, 25, step=5),
                    ui.input_slider("sc_pauv", "Taux de pauvreté", 0, 100, 10, step=5),
                    ui.input_slider("sc_age", "Population jeune", 0, 100, 10, step=5),
                    ui.input_slider("sc_n", "Nombre de carreaux affichés", 5, 30, 10, step=5),
                    ui.p("Poids du rapport : 30 / 25 / 25 / 10 / 10. Les poids sont ramenés à 100 %.",
                         style=f"font-size:12px;color:{GRIS}"), width=300),
                ui.output_ui("sc_carte"),
                ui.layout_columns(
                    ui.card(ui.card_header("Meilleurs carreaux avec tes poids"), ui.output_ui("sc_table")),
                    ui.card(ui.card_header("Tableau 4 du rapport (poids 30/25/25/10/10)"), ui.output_data_frame("sc_rapport"),
                            ui.p("Les stations du rapport ont été géocodées par adresse : les rangs diffèrent un peu, mais ce sont les mêmes "
                                 "quartiers (Reynerie, Bellefontaine, Empalot, Arènes...).", style=f"font-size:12px;color:{GRIS}")),
                    col_widths=[7, 5]),
            )),
        ui.nav_panel(
            "Croiser les deux",
            ui.layout_sidebar(
                ui.sidebar(ui.input_slider("cr_n", "Taille du « top » de chaque méthode", 10, 200, 50, step=10), width=300),
                ui.output_ui("cr_kpi"),
                ui.output_ui("cr_carte"),
            )),
    ))

page_tester = ui.nav_panel(
    "9 · Tester",
    ui.layout_columns(
        ui.div(note("Clique n'importe où dans Toulouse sur la carte : l'application te donne le verdict pour le carreau de 200 m."),
               ui.output_ui("te_carte")),
        ui.output_ui("te_fiche"),
        col_widths=[8, 4]),
)

app_ui = ui.page_navbar(
    page_accueil, page_donnees, page_brute, page_carroyage, page_gares, page_socio, page_distances,
    page_modele, page_ouvrir, page_tester,
    title="Kebabs · Toulouse", header=ui.tags.style(CSS), fillable=False,
    footer=ui.p("Données : kebab-frites.com · Insee carroyage 200 m · Tisséo · SNCF · OpenStreetMap · Toulouse Métropole",
                style=f"text-align:center;color:{GRIS};font-size:12px;margin:20px 0"))

# ==================================================================================================
# 5. SERVEUR
# ==================================================================================================


def server(input, output, session):
    # ----------------------------------------------------------------- 1 Données
    @reactive.calc
    def k_filtre():
        d = K.copy()
        if input.do_zone() == "toul":
            d = d[d.toulouse]
        if input.do_avis():
            d = d[d.Avis > 0]
        lo, hi = input.do_note()
        d = d[(d.Note.fillna(0) >= lo) & (d.Note.fillna(0) <= hi)]
        return d

    @render.ui
    def do_kpi():
        d = k_filtre()
        a = d[d.Avis > 0]
        return ui.layout_columns(
            carte_chiffre(str(len(d)), "kebabs"), carte_chiffre(str(len(a)), "avec avis", True),
            carte_chiffre(str(int(d.Avis.sum())), "avis au total"),
            carte_chiffre(fr(a.Note.mean(), 2) + " / 6" if len(a) else "–", "note moyenne", True),
            carte_chiffre(fr((a.Note * a.Avis).sum() / a.Avis.sum(), 2) + " / 6" if len(a) else "–", "note pondérée"),
            col_widths=[2, 2, 2, 3, 3])

    @render.plot
    def do_hist():
        a = k_filtre()
        a = a[a.Avis > 0]
        fig, ax = plt.subplots(layout="constrained")
        ax.hist(a.Note, bins=np.arange(1, 6.6, 0.5), color=ORANGE, edgecolor="#fff")
        ax.set_xlabel("note (sur 6)")
        ax.set_ylabel("nombre de kebabs")
        style_axes(ax)
        return fig

    @render.plot
    def do_cp():
        d = k_filtre()
        s = d.groupby("cp").size().sort_values(ascending=False).head(12)[::-1]
        fig, ax = plt.subplots(layout="constrained")
        ax.barh(s.index.astype(str), s.values, color=ROUGE)
        ax.set_xlabel("nombre de kebabs")
        style_axes(ax)
        return fig

    @render.data_frame
    def do_table():
        d = k_filtre()[["Nom", "Addresse", "Note", "Avis"]].sort_values("Avis", ascending=False)
        return render.DataGrid(d.rename(columns={"Addresse": "Adresse"}), filters=True, width="100%", height="520px")

    # ----------------------------------------------------------------- 2 Carte brute
    @render.ui
    def br_carte():
        d = K[(K.Note.fillna(0) >= input.br_note()) | (K.Avis == 0)]
        if not input.br_sans_avis():
            d = d[d.Avis > 0]
        tr = TR
        coul_tr = {"metro": "#1c7ed6", "tram": "#2f9e44", "gare": "#212529"}
        couches = [{"nom": "Kebabs", "type": "pts", "data": fond_kebabs(d, input.br_rayon())}]
        for t, nom in (("metro", "Stations de métro"), ("tram", "Arrêts de tramway"), ("gare", "Gares SNCF")):
            s = tr[tr.type == t]
            couches.append({"nom": nom, "type": "pts", "contour": "#fff",
                            "data": [[r.lat, r.lon, 5 if t != "gare" else 7, coul_tr[t],
                                      f"{nom[:-1] if nom.endswith('s') else nom} : {r.nom}" +
                                      (f" (ligne {r.ligne})" if t != "gare" else "")] for r in s.itertuples()]})
        couches.append({"nom": "Zones de rencontre", "type": "lines", "couleur": "#7048e8", "poids": 3, "data": ZONES, "visible": False})
        cols_poi = {"fastfood": "#e8590c", "restaurant": "#f59f00", "residence_etudiante": "#ae3ec9", "universite": "#0b7285",
                    "lycee": "#364fc7", "cinema": "#c2255c", "centre_commercial": "#5f3dc4", "magasin": "#868e96",
                    "boite_de_nuit": "#212529"}
        for cat, nom in VAR_NOMS.items():
            s = POIS[POIS.categorie == cat]
            couches.append({"nom": "POI · " + nom, "type": "pts", "visible": False, "contour": cols_poi[cat],
                            "data": [[r.lat, r.lon, 3, cols_poi[cat], f"{nom} : {r.nom if isinstance(r.nom, str) else '(sans nom)'}"]
                                     for r in s.itertuples()]})
        leg = (LEG_NOTE + "<hr style='margin:5px 0'><span class='rond' style='background:#1c7ed6'></span>métro<br>"
               "<span class='rond' style='background:#2f9e44'></span>tramway<br><span class='rond' style='background:#212529'></span>gare SNCF")
        return carte_html(couches, legende=leg)

    # ----------------------------------------------------------------- 3 Carroyage
    @render.ui
    def ca_carte():
        v = input.ca_var()
        cols, leg = classes(C[v], PAL_PROBA if v == "proba_kebab" else PAL_SEQ, discret=(v == "nb_kebabs"), pct=(v == "proba_kebab"))
        fmt = (lambda x: fr(100 * x, 1) + " %") if v == "proba_kebab" else (lambda x: fr(x, 1))
        data = []
        for i, r in enumerate(C.itertuples()):
            val = getattr(r, v)
            tip = (f"<b>{VARS_CARTE[v]} : {fmt(val)}</b><br>Habitants : {fr(r.ind, 0)}<br>Kebabs : {int(r.nb_kebabs)}"
                   f"<br>Kebab le plus proche : {fr(r.dist_kebab_proche, 0)} m")
            data.append([ANNEAUX[i], cols[i], 0.78, tip])
        couches = [{"nom": "Carreaux de 200 m", "type": "polys", "data": data}]
        if input.ca_keb():
            couches.append({"nom": "Kebabs", "type": "pts", "contour": "#fff", "data": fond_kebabs(K)})
        return carte_html(couches, zoom=12, legende=f"<h1>{VARS_CARTE[v]}</h1>{leg}")

    @render.ui
    def ca_note():
        v = input.ca_var()
        a, s = C[C.kebab == 1][v], C[C.kebab == 0][v]
        return note(f"{VARS_CARTE[v]} : moyenne {fr(a.mean(), 2)} pour les {len(a)} carreaux avec kebab, "
                    f"{fr(s.mean(), 2)} pour les {len(s)} carreaux sans kebab.")

    # ----------------------------------------------------------------- 4 Gares et notes
    @reactive.calc
    def gares_data():
        types = ENSEMBLES_STATIONS[input.ga_ref()]
        col = "dist_" + types[-1] + str(len(types))
        d = K[K.toulouse].copy()
        d["dist"] = d[col]
        d["station"] = d["st_" + types[-1] + str(len(types))]
        if input.ga_avis():
            d = d[d.Avis > 0]
        pas = int(input.ga_pas())
        bornes = [0] + [pas * i for i in range(1, 5)] + [np.inf]
        etiq = [f"{bornes[i]} - {bornes[i + 1]} m" for i in range(4)] + [f"Plus de {bornes[4]} m"]
        d["tranche"] = pd.cut(d["dist"], bornes, labels=etiq, include_lowest=True)
        return d

    @reactive.calc
    def gares_table():
        d = gares_data()
        d = d[d.Avis > 0]
        g = d.groupby("tranche", observed=False)
        t = pd.DataFrame({"Nb kebabs": g.size(), "Total avis": g.Avis.sum(), "Note moyenne": g.Note.mean(),
                          "Note pondérée": g.apply(lambda x: (x.Note * x.Avis).sum() / x.Avis.sum() if x.Avis.sum() > 0 else np.nan)})
        return t.reset_index().rename(columns={"tranche": "Tranche"})

    @render.ui
    def ga_kpi():
        d = gares_data()
        d = d[d.Avis > 0]
        r = spearmanr(d.dist, d.Note)
        return ui.layout_columns(
            carte_chiffre(str(len(d)), "kebabs avec avis (Toulouse)"), carte_chiffre(str(int(d.Avis.sum())), "avis au total", True),
            carte_chiffre(f"{fr(r.statistic, 2)}", f"corrélation de Spearman distance / note (p = {fr(r.pvalue, 2)})"),
            carte_chiffre(fr(d.dist.median(), 0) + " m", "distance médiane à la station", True), col_widths=[3, 3, 3, 3])

    @render.ui
    def ga_barres():
        t = gares_table()
        fig = go.Figure()
        fig.add_bar(x=t["Tranche"], y=t["Note moyenne"], name="Note moyenne", marker_color=ORANGE,
                    text=[fr(v, 2) for v in t["Note moyenne"]], textposition="outside")
        fig.add_bar(x=t["Tranche"], y=t["Note pondérée"], name="Note pondérée (avis)", marker_color=ROUGE,
                    text=[fr(v, 2) for v in t["Note pondérée"]], textposition="outside")
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 6.5], title="note /6"), xaxis_title="distance à la station la plus proche",
                          legend=dict(orientation="h", y=-0.25))
        return html_plotly(fig, 400)

    @render.ui
    def ga_nuage():
        d = gares_data()
        d = d[d.Avis > 0]
        fig = go.Figure(go.Scatter(x=d.dist, y=d.Note, mode="markers", text=d.Nom + " · " + d.station.astype(str),
                                   customdata=d.Avis, marker=dict(size=np.clip(np.sqrt(d.Avis) * 4, 6, 40), color=ORANGE, opacity=.7,
                                                                   line=dict(color="#fff", width=1)),
                                   hovertemplate="%{text}<br>%{x:.0f} m · note %{y}/6 · %{customdata} avis<extra></extra>"))
        fig.update_layout(xaxis_title="distance à la station la plus proche (m)", yaxis=dict(title="note /6", range=[0, 6.3]))
        return html_plotly(fig, 400)

    @render.data_frame
    def ga_table():
        t = gares_table().copy()
        for c in ("Note moyenne", "Note pondérée"):
            t[c] = t[c].round(2)
        return render.DataGrid(t)

    @render.data_frame
    def ga_rapport():
        return render.DataGrid(RAPPORT_T3)

    @render.ui
    def ga_note():
        t = gares_table().dropna(subset=["Note pondérée"])
        t = t[t["Nb kebabs"] >= 3]
        meilleure = t.sort_values("Note pondérée", ascending=False).iloc[0]
        return ui.TagList(
            note(f"Avec ces réglages, la meilleure note pondérée ({fr(meilleure['Note pondérée'], 2)}/6) est dans la tranche "
                 f"« {meilleure['Tranche']} » ({int(meilleure['Nb kebabs'])} kebabs, {int(meilleure['Total avis'])} avis). "
                 "Les tranches avec très peu de kebabs ou d'avis ne permettent pas de conclure."),
            note("Attention : le tableau du rapport a été calculé avec des stations géocodées à partir de leur adresse (code R). "
                 "Ici, les distances utilisent les coordonnées officielles Tisséo / SNCF, donc les effectifs par tranche diffèrent. "
                 "Dans les deux cas, la proximité immédiate d'une station ne donne pas les meilleures notes.", attention=True))

    # ----------------------------------------------------------------- 5 Socio-demographie
    @reactive.calc
    def spearman_table():
        noms = {"pop": "Densité de population", "taux_pauv": "Taux de pauvreté", "age_median": "Âge médian",
                "taux_log_soc": "Logements sociaux"}
        lignes = []
        for v, n in noms.items():
            a = C[[v, "densite_kebabs_km2"]].dropna()
            r = spearmanr(a[v], a.densite_kebabs_km2)
            lignes.append({"v": v, "Variable": n, "n": len(a), "rho": r.statistic, "p": r.pvalue})
        t = pd.DataFrame(lignes)
        o = t["p"].argsort().to_numpy()
        m = len(t)
        adj = np.empty(m)
        ps = t["p"].to_numpy()[o] * m / (np.arange(m) + 1)
        adj[o] = np.minimum.accumulate(ps[::-1])[::-1].clip(max=1)
        t["p_ajustée"] = adj
        t["rho du rapport"] = t["v"].map(RAPPORT_SPEARMAN)
        return t

    @render.data_frame
    def so_table():
        t = spearman_table().copy()
        t["rho"] = t["rho"].round(4)
        t["p"] = t["p"].map(lambda x: f"{x:.2g}")
        t["p_ajustée"] = t["p_ajustée"].map(lambda x: f"{x:.2g}")
        return render.DataGrid(t[["Variable", "n", "rho", "rho du rapport", "p", "p_ajustée"]])

    @render.ui
    def so_box():
        v = input.so_var()
        fig = go.Figure()
        for k, nom, coul in ((0, "sans kebab", "#868e96"), (1, "avec kebab", ORANGE)):
            fig.add_trace(go.Box(y=C[C.kebab == k][v], name=f"{nom} (n={int((C.kebab == k).sum())})", marker_color=coul, boxmean=True))
        fig.update_layout(yaxis=dict(title=VARS_CARTE[v], type="log" if input.so_log() else "linear"), showlegend=False)
        return html_plotly(fig, 380)

    @render.ui
    def so_note():
        t = spearman_table()
        return note("Lecture : une corrélation positive modérée avec la densité de population (ρ ≈ +0,16), légère avec la pauvreté "
                    "(ρ ≈ +0,11), légèrement négative avec l'âge médian (ρ ≈ −0,09 : quartiers jeunes), nulle avec les logements sociaux. "
                    "Les valeurs de la colonne « rho du rapport » sont celles publiées ; l'écart avec les nôtres est très faible "
                    "(traitement des valeurs manquantes).")

    # ----------------------------------------------------------------- 6 Distances
    @render.data_frame
    def di_table():
        a, s = C[C.kebab == 1], C[C.kebab == 0]
        lignes = []
        for col, nom in VARS_DIST.items():
            p = mannwhitneyu(a[col], s[col], alternative="two-sided").pvalue
            lignes.append({"Distance à": nom, "Moy. avec kebab (m)": round(a[col].mean()), "Moy. sans kebab (m)": round(s[col].mean()),
                           "Méd. avec (m)": round(a[col].median()), "Méd. sans (m)": round(s[col].median()),
                           "Écart (m)": round(a[col].mean() - s[col].mean()), "p (Mann-Whitney)": f"{p:.2g}"})
        return render.DataGrid(pd.DataFrame(lignes), height="360px")

    @render.plot
    def di_pair():
        v = list(input.di_vars())[:5]
        if len(v) < 2:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Choisis au moins 2 variables\ndans la colonne de gauche", ha="center", va="center", fontsize=13)
            ax.axis("off")
            return fig
        log = input.di_log()
        f = (lambda x: np.log10(x + 1)) if log else (lambda x: x)
        n = len(v)
        fig, axs = plt.subplots(n, n, figsize=(10, 10), layout="constrained")
        sans, avec = C[C.kebab == 0], C[C.kebab == 1]
        for i, yv in enumerate(v):
            for j, xv in enumerate(v):
                ax = axs[i, j]
                if i == j:
                    bins = np.linspace(f(C[xv]).min(), f(C[xv]).max(), 30)
                    ax.hist(f(sans[xv]), bins=bins, density=True, color="#adb5bd", alpha=.8, label="sans kebab")
                    ax.hist(f(avec[xv]), bins=bins, density=True, color=ORANGE, alpha=.65, label="avec kebab")
                else:
                    ax.scatter(f(sans[xv]), f(sans[yv]), s=6, color="#adb5bd", alpha=.45, linewidths=0)
                    ax.scatter(f(avec[xv]), f(avec[yv]), s=16, color=ORANGE, alpha=.9, edgecolor="#fff", linewidths=.3)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=7)
                if i == n - 1:
                    ax.set_xlabel(VARS_DIST[xv] + (" (log)" if log else " (m)"), fontsize=8)
                if j == 0:
                    ax.set_ylabel(VARS_DIST[yv] + (" (log)" if log else " (m)"), fontsize=8)
        axs[0, 0].legend(fontsize=8, loc="upper right")
        return fig

    @render.ui
    def di_box():
        c = input.di_var()
        fig = go.Figure()
        for k, nom, coul in ((0, "sans kebab", "#868e96"), (1, "avec kebab", ORANGE)):
            fig.add_trace(go.Box(y=C[C.kebab == k][c] + (1 if input.di_log() else 0), name=f"{nom} (n={int((C.kebab == k).sum())})",
                                 marker_color=coul, boxmean=True))
        fig.update_layout(yaxis=dict(title="distance (m)", type="log" if input.di_log() else "linear"), showlegend=False,
                          title=f"Distance à : {VARS_DIST[c]}")
        return html_plotly(fig, 380)

    # ----------------------------------------------------------------- 7 Modele
    @reactive.effect
    @reactive.event(input.mo_prev)
    def _():
        ui.update_slider("mo_seuil", value=round(float(C.kebab.mean()), 2))

    @reactive.calc
    def mo_proba():
        return MODELES[input.mo_spec()]["proba"][input.mo_cv()]

    @render.ui
    def mo_kpi():
        p = mo_proba()
        pred = (p >= input.mo_seuil()).astype(int)
        m = MODELES[input.mo_spec()]["auc"]
        return ui.layout_columns(
            carte_chiffre(fr(m["classique"], 3), "AUC validation classique"),
            carte_chiffre(fr(m["spatiale"], 3), "AUC validation spatiale", True),
            carte_chiffre(fr(f1_score(Y, pred), 2), "F1-score (au seuil)"),
            carte_chiffre(fr(precision_score(Y, pred, zero_division=0), 2), "précision", True),
            carte_chiffre(fr(recall_score(Y, pred), 2), "rappel"), col_widths=[2, 2, 2, 3, 3])

    @render.ui
    def mo_or():
        c = MODELES[input.mo_spec()]["coef"]
        fig = go.Figure(go.Bar(y=c.variable, x=c.odds_ratio, orientation="h",
                               marker_color=[ROUGE if v < 1 else "#1c7ed6" for v in c.odds_ratio],
                               text=[fr(v, 2) for v in c.odds_ratio], textposition="outside"))
        fig.add_vline(x=1, line_dash="dash", line_color="#555")
        fig.update_layout(xaxis=dict(title="odds ratio (< 1 : plus c'est loin, moins de kebab)", range=[0, 1.7]),
                          yaxis=dict(autorange="reversed"))
        return html_plotly(fig, 430)

    @render.ui
    def mo_roc():
        p = mo_proba()
        fpr, tpr, _ = roc_curve(Y, p)
        pr, rc, _ = precision_recall_curve(Y, p)
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"ROC (AUC {roc_auc_score(Y, p):.2f})",
                                                            f"Précision-rappel (AP {average_precision_score(Y, p):.2f})"))
        fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=ORANGE, width=3), row=1, col=1, showlegend=False)
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#aaa", dash="dash"), row=1, col=1, showlegend=False)
        fig.add_scatter(x=rc, y=pr, mode="lines", line=dict(color=ROUGE, width=3), row=1, col=2, showlegend=False)
        fig.add_hline(y=float(Y.mean()), line_dash="dash", line_color="#aaa", row=1, col=2)
        fig.update_xaxes(title_text="faux positifs", row=1, col=1)
        fig.update_yaxes(title_text="vrais positifs", row=1, col=1)
        fig.update_xaxes(title_text="rappel", row=1, col=2)
        fig.update_yaxes(title_text="précision", row=1, col=2)
        return html_plotly(fig, 430)

    @render.plot
    def mo_conf():
        pred = (mo_proba() >= input.mo_seuil()).astype(int)
        cm = confusion_matrix(Y, pred, labels=[0, 1])
        fig, ax = plt.subplots(layout="constrained")
        ax.imshow(cm, cmap="Oranges")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=15, fontweight="bold",
                        color="#fff" if cm[i, j] > cm.max() / 2 else "#222")
        ax.set_xticks([0, 1], ["sans kebab", "avec kebab"])
        ax.set_yticks([0, 1], ["sans kebab", "avec kebab"])
        ax.set_xlabel("prédit")
        ax.set_ylabel("réel")
        return fig

    @render.data_frame
    def mo_calib():
        p = mo_proba()
        d = pd.DataFrame({"p": p, "y": Y})
        d["tranche"] = pd.qcut(d.p.rank(method="first"), 10, labels=[str(i) for i in range(1, 11)])
        g = d.groupby("tranche", observed=True).agg(proba_moyenne=("p", "mean"), vrai=("y", "mean"), carreaux=("y", "size"))
        g["Proba moyenne (%)"] = (100 * g.proba_moyenne).round(1)
        g["Part réelle avec kebab (%)"] = (100 * g.vrai).round(1)
        g = g.reset_index().rename(columns={"tranche": "Tranche (10 = mieux notés)", "carreaux": "Carreaux"})
        return render.DataGrid(g[["Tranche (10 = mieux notés)", "Carreaux", "Proba moyenne (%)", "Part réelle avec kebab (%)"]])

    # ----------------------------------------------------------------- 8 Ou ouvrir
    @reactive.calc
    def candidats():
        d = C[(C.kebab == 0) & (C.ind >= input.ou_hab()) & (C.dist_kebab_proche >= input.ou_dist())]
        return d.sort_values("proba_kebab", ascending=False).head(input.ou_n()).reset_index()

    @render.ui
    def ou_carte():
        cols, leg = classes(C["proba_kebab"], PAL_PROBA, pct=True)
        data = [[ANNEAUX[i], cols[i], 0.75, carreau_info(i)] for i in range(len(C))]
        cd = candidats()
        num = [[r.lat_c, r.lon_c, i + 1,
                f"<b>Candidat n°{i + 1}</b><br>Probabilité : {fr(100 * r.proba_kebab, 1)} %<br>Habitants : {fr(r.ind, 0)}"
                f"<br>Kebab le plus proche : {fr(r.dist_kebab_proche, 0)} m<br><a target='_blank' href='{lien_gmaps(r.lat_c, r.lon_c)}'>Google Maps</a>"]
               for i, r in enumerate(cd.itertuples())]
        couches = [{"nom": "Probabilité par carreau", "type": "polys", "data": data},
                   {"nom": "Kebabs existants", "type": "pts", "contour": "#fff", "data": [[a, b, 3, "#000", ""] for a, b in zip(K.lat, K.lon)]},
                   {"nom": "Candidats", "type": "num", "data": num}]
        return carte_html(couches, legende="<h1>Probabilité d'un kebab</h1>" + leg + "<span style='color:#555'>Les numéros sont les candidats.</span>")

    @render.ui
    def ou_table():
        cd = candidats()
        t = pd.DataFrame({"Rang": range(1, len(cd) + 1), "Proba (%)": [fr(100 * v, 1) for v in cd.proba_kebab],
                          "Habitants": cd.ind.round().astype(int), "Kebab proche (m)": cd.dist_kebab_proche.astype(int),
                          "Fast-food (m)": cd.dist_fastfood.round().astype(int), "Restaurant (m)": cd.dist_restaurant.round().astype(int),
                          "Capitole (m)": cd.dist_capitole.round().astype(int), "Station": cd.metro_proche})
        return ui.card(ui.card_header(f"Les {len(cd)} meilleurs carreaux candidats"),
                       tableau_html(t, [lien_gmaps(a, b) for a, b in zip(cd.lat_c, cd.lon_c)]))

    @reactive.calc
    def score_perso():
        w = [input.sc_pop(), input.sc_conc(), input.sc_met(), input.sc_pauv(), input.sc_age()]
        if sum(w) == 0:
            w = [1, 1, 1, 1, 1]
        return score_multicritere(w)

    @reactive.calc
    def top_score():
        s = score_perso()
        return C.assign(score_p=s).sort_values("score_p", ascending=False).head(input.sc_n()).reset_index()

    @render.ui
    def sc_carte():
        s = score_perso()
        cols, leg = classes(s, PAL_SEQ)
        data = [[ANNEAUX[i], cols[i], 0.75, carreau_info(i) + f"<br><b>Score avec tes poids : {fr(s.iloc[i], 1)}</b>"] for i in range(len(C))]
        t = top_score()
        num = [[r.lat_c, r.lon_c, i + 1, f"<b>n°{i + 1}</b> · score {fr(r.score_p, 1)}<br>Station : {r.metro_proche} ({fr(r.dist_metro, 0)} m)"
                f"<br><a target='_blank' href='{lien_gmaps(r.lat_c, r.lon_c)}'>Google Maps</a>"] for i, r in enumerate(t.itertuples())]
        couches = [{"nom": "Score par carreau", "type": "polys", "data": data},
                   {"nom": "Kebabs existants", "type": "pts", "contour": "#fff", "data": [[a, b, 3, "#000", ""] for a, b in zip(K.lat, K.lon)]},
                   {"nom": "Meilleurs carreaux", "type": "num", "data": num}]
        return carte_html(couches, hauteur=520, legende="<h1>Score multicritère</h1>" + leg)

    @render.ui
    def sc_table():
        t = top_score()
        d = pd.DataFrame({"Rang": range(1, len(t) + 1), "Score": [fr(v, 1) for v in t.score_p], "Station": t.metro_proche,
                          "Dist. (m)": t.dist_metro.astype(int), "Kebabs": t.nb_kebabs.astype(int),
                          "Âge méd.": t.age_median.astype(int), "Pauvreté (%)": [fr(v, 1) for v in t.taux_pauv]})
        return tableau_html(d, [lien_gmaps(a, b) for a, b in zip(t.lat_c, t.lon_c)])

    @render.data_frame
    def sc_rapport():
        r = REF_TOP.head(10)
        return render.DataGrid(pd.DataFrame({"Rang": r.classement, "Lat ; Lon": [f"{a:.4f} ; {b:.4f}" for a, b in zip(r.latitude, r.longitude)],
                                             "Station": r.metro_proche, "Dist. (m)": r.distance_metro,
                                             "Score": r.score_implantation.round(2)}), height="auto")

    @reactive.calc
    def croisement():
        n = input.cr_n()
        a = set(C.sort_values("proba_kebab", ascending=False)[(C.kebab == 0)].head(n).index)
        b = set(C[C.kebab == 0].sort_values("score_r", ascending=False).head(n).index)
        return a, b

    @render.ui
    def cr_kpi():
        a, b = croisement()
        return ui.layout_columns(carte_chiffre(str(len(a)), "top du modèle (sans kebab)"), carte_chiffre(str(len(b)), "top du score R (sans kebab)", True),
                                 carte_chiffre(str(len(a & b)), "carreaux dans les deux tops"), col_widths=[4, 4, 4])

    @render.ui
    def cr_carte():
        a, b = croisement()
        def pts(ens, coul, nom):
            return {"nom": nom, "type": "pts", "contour": "#fff", "data": [[C.lat_c[i], C.lon_c[i], 7, coul, carreau_info(i)] for i in ens]}
        couches = [pts(a - b, "#1c7ed6", "Modèle seulement"), pts(b - a, "#f08c00", "Score R seulement"),
                   pts(a & b, "#c2255c", "Dans les deux"),
                   {"nom": "Kebabs existants", "type": "pts", "contour": "#fff", "data": [[x, y, 3, "#000", ""] for x, y in zip(K.lat, K.lon)]}]
        leg = ("<h1>Où les deux méthodes se rejoignent</h1><span class='rond' style='background:#c2255c'></span>dans les deux<br>"
               "<span class='rond' style='background:#1c7ed6'></span>modèle seulement<br><span class='rond' style='background:#f08c00'></span>score R seulement")
        return carte_html(couches, hauteur=540, legende=leg)

    # ----------------------------------------------------------------- 9 Tester
    @render.ui
    def te_carte():
        cols, leg = classes(C["proba_kebab"], PAL_PROBA, pct=True)
        data = [[ANNEAUX[i], cols[i], 0.55, None] for i in range(len(C))]
        couches = [{"nom": "Probabilité par carreau", "type": "polys", "data": data},
                   {"nom": "Kebabs existants", "type": "pts", "contour": "#fff", "data": fond_kebabs(K)}]
        return carte_html(couches, hauteur=660, clic=True, legende="<h1>Clique sur la carte</h1>" + leg)

    @render.ui
    def te_fiche():
        c = input.clic_carte()
        if not c:
            return ui.card(ui.card_header("Verdict"), ui.p("Clique sur la carte pour choisir un endroit.", style=f"color:{GRIS}"))
        x, y = T_WGS_ETRS.transform(c["lon"], c["lat"])
        idc = f"CRS3035RES200mN{int(np.floor(y / 200) * 200)}E{int(np.floor(x / 200) * 200)}"
        i = IDX_CARREAU.get(idc)
        if i is None:
            return ui.card(ui.card_header("Verdict"),
                           ui.p("Cet endroit est hors des 1 924 carreaux habités de Toulouse étudiés. Clique plus près du centre ou sur une zone colorée."))
        r = C.iloc[i]
        ok = (r.kebab == 0) and (r.ind >= 50) and (r.dist_kebab_proche >= 200)
        if r.kebab:
            verdict, coul = "Déjà un kebab ici", "#868e96"
        elif ok and r.rang_proba <= 150:
            verdict, coul = "Bon candidat", "#2b8a3e"
        elif ok:
            verdict, coul = "Possible", "#f08c00"
        else:
            verdict, coul = "Peu recommandé", "#c92a2a"
        raisons = []
        if r.kebab == 0 and r.ind < 50:
            raisons.append(f"seulement {fr(r.ind, 0)} habitants (minimum 50)")
        if r.kebab == 0 and r.dist_kebab_proche < 200:
            raisons.append(f"un kebab à {fr(r.dist_kebab_proche, 0)} m ({r.nom_kebab_proche})")
        med = C[C.kebab == 1]
        lignes = "".join(f"<tr><td>{n}</td><td><b>{fr(r[col], 0)}</b> m</td><td>{fr(med[col].median(), 0)} m</td></tr>"
                         for col, n in (("dist_fastfood", "Fast-food"), ("dist_restaurant", "Restaurant"), ("dist_residence_etudiante", "Résidence étudiante"),
                                        ("dist_zone_rencontre", "Zone de rencontre"), ("dist_capitole", "Capitole"), ("dist_metro", "Station de métro")))
        return ui.card(
            ui.card_header("Verdict pour ce carreau"),
            ui.HTML(f"<span class='verdict' style='background:{coul}'>{verdict}</span>"),
            ui.HTML(f"<p style='margin-top:10px;font-size:14px'>Probabilité d'un kebab : <b>{fr(100 * r.proba_kebab, 1)} %</b> "
                    f"(rang {int(r.rang_proba)} sur {len(C)})<br>Habitants : <b>{fr(r.ind, 0)}</b><br>"
                    f"Kebabs dans le carreau : <b>{int(r.nb_kebabs)}</b> · à moins de 500 m : <b>{int(r.nb_kebabs_500m)}</b><br>"
                    f"Plus proche : <b>{r.nom_kebab_proche}</b> à {fr(r.dist_kebab_proche, 0)} m<br>"
                    f"Station : <b>{r.metro_proche}</b> à {fr(r.dist_metro, 0)} m<br>Score multicritère : <b>{fr(r.score_r, 1)}</b>/100</p>"),
            ui.HTML(("<p style='color:#a61e1e;font-size:13px'>À noter : " + " ; ".join(raisons) + ".</p>") if raisons else ""),
            ui.HTML("<table class='table table-sm' style='font-size:12px'><thead><tr><th>Distance à</th><th>Ici</th>"
                    "<th>Médiane carreaux avec kebab</th></tr></thead><tbody>" + lignes + "</tbody></table>"),
            ui.HTML(f"<a target='_blank' href='{lien_gmaps(r.lat_c, r.lon_c)}'>Voir sur Google Maps</a>"),
            ui.p("Aide au ciblage avant prospection : ni loyers, ni locaux disponibles, ni flux réels de passants ne sont pris en compte.",
                 style=f"font-size:11px;color:{GRIS};margin-top:8px"))


app = App(app_ui, server)

if __name__ == "__main__":
    import asyncio
    import threading
    import time
    import webbrowser
    from shiny import run_app

    try:
        asyncio.get_running_loop()
        console = True  # console avec boucle deja active (Spyder, Jupyter, RStudio...)
    except RuntimeError:
        console = False

    if console:
        threading.Thread(target=lambda: run_app(app, port=8000, launch_browser=False), daemon=True).start()
        time.sleep(2)
        webbrowser.open("http://127.0.0.1:8000")
        print("Shiny lance sur http://127.0.0.1:8000 (arret : redemarre la console)")
    else:
        run_app(app, port=8000, launch_browser=True)
