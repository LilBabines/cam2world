# cam2world — projeter une caméra fixe dans le monde réel

Une caméra fixe voit la scène en perspective. cam2world estime son modèle physique (focale,
position, hauteur, cap, tangage, roulis, distorsion) pour **projeter chaque pixel dans le monde
réel, vu de dessus**, sur n'importe quelle couche géoréférencée : image satellite ou aérienne
haute résolution, orthophoto drone, carte marine, export de tuiles... Le modèle est estimé à
partir de paires de points (pixel caméra ↔ pixel de la couche de référence). Tout le calcul
géométrique passe par OpenCV.

**Hypothèse de plan.** Un pixel caméra est projeté sur un plan horizontal d'altitude
`--plane-z` (plan d'eau, quais). Ce qui dépasse du plan (relief, mâts, toits) est projeté trop
loin : cam2world convient à ce qui est à la surface de l'eau ou au sol plat, pas au relief.

## Installation
    pip install -e .                     # installe la commande `cam2world` et ses dépendances
    sudo apt install python3-tk          # tkinter pour l'interface de pointage

Sans installation, `python -m cam2world ...` marche depuis la racine du dépôt (dépendances :
numpy scipy opencv-python-headless matplotlib pillow rasterio pyproj). Tests : `pip install
pytest && pytest`. Le dépôt contient un exemple : `img.jpg` (caméra) et `sat.tif` (couche).

## Couche de référence (`--layer`)
N'importe quel raster géoréférencé lisible par GDAL/rasterio : GeoTIFF, JPEG2000, VRT, PNG ou
JPEG + fichier monde... en RVB, une bande (ombrage de MNT) ou palette (carte scannée).

- **Repère sol** : toujours en mètres, X = est, Y = nord. Une couche en UTM garde son CRS ;
  toute autre projection (degrés, Web Mercator, Lambert, pieds...) est ramenée à la zone UTM
  locale, où les distances sont justes à mieux que 0,1 % près. Le cap (`yaw`) est compté depuis
  le nord de cette grille UTM, à moins de 3° du nord géographique.
- **Un modèle, plusieurs couches** : le modèle mémorise son repère sol (`crs_xy_epsg`). Dès
  qu'une commande reçoit `--model`, la couche est ramenée dans ce repère : un modèle calibré
  sur une image satellite sert tel quel pour projeter sur une orthophoto drone ou une carte.
- **Couche non géoréférencée** (PNG/JPG simple) : ajouter `--gsd 0.5` (m/pixel), le repère sol
  devient local et il n'y a pas de sortie lat/lon.
- **Pixels** : coordonnées continues, (0, 0) = coin haut-gauche de la couche.
- La couche est chargée en entier en mémoire : au-delà de quelques centaines de millions de
  pixels, découpe-la autour de la zone utile avant de pointer (les paires sont enregistrées
  en pixels de la couche).

`--sat` (ancien nom de `--layer`), `SatImage` (ancien nom de `GeoLayer`) et les fichiers de
paires écrits avec les clés `sat_px` / `sat_image` restent acceptés.

## Workflow (une caméra)

1. Pointer 20-40 paires, bien réparties, uniquement sur le plan de référence
   (angles de pontons, pieds de bittes, arêtes de quai au niveau de l'eau ; jamais de mât/toit,
   rien près de l'horizon) :

       cam2world pick --cam cam1.jpg --layer ref.tif --pairs cam1_pairs.json

   Interface tkinter : clic gauche caméra puis clic gauche couche ; molette = zoom autour du
   curseur ; clic droit maintenu = déplacer ; f ajuste, u annule, s sauve, q sauve et quitte.
   Touche `h` : mode horizon — les clics sur l'image caméra pointent la ligne d'horizon marin
   (5 à 10 points répartis sur toute la largeur). C'est la contrainte la plus forte de toute
   l'image : elle fixe tangage et roulis et empêche focale et hauteur de dériver.
   `--ui mpl` pour l'ancienne interface matplotlib.

2. Calibrer. Initialisation automatique par homographie + RANSAC, ou depuis ton fichier existant :

       cam2world calib --cam cam1.jpg --layer ref.tif --pairs cam1_pairs.json \
              --out cam1.json --loo --compare-dist --fig cam1_residus.png
       # avec ton JSON :   --init legacy.json   (ajouter --cam-px col,row si la couche n'a pas de CRS)
       # focale a priori pour l'init auto :  --f0 6500

   **A priori (fortement conseillé)** : sur un plan, position, focale et tangage sont couplés ;
   avec peu de points l'optimiseur peut partir vers une solution absurde. Donne ce que tu sais :

       --prior-pos 130,820         # position caméra en pixels de la couche (col,row)
       --prior-latlon 41.3405,9.2561   # ou en degrés WGS84 ; --prior-xy X,Y en mètres (repère sol)
       --prior-sigma 10            # incertitude (m) sur la position
       --prior-h 40,5              # hauteur a priori et son sigma (m)
       --prior-f 6500,800          # focale a priori (px) si tu en as une idée

   Des bornes physiques sont toujours actives (focale, hauteur, distorsion) ; si un
   paramètre finit "bloqué à une borne", le message te dit lequel fixer.

   `--free` choisit les paramètres estimés (défaut : f,Xc,Yc,Zc,yaw,pitch,roll,k1).
   cx,cy restent au centre et fx = fy : ce sont les hypothèses qui rendent le problème
   identifiable sur un plan. `--compare-dist` dit quels coefficients de distorsion
   sont réellement justifiés par la validation leave-one-out.

3. Re-pointer avec assistance (le modèle prédit la position sur la couche de chaque clic caméra) :

       cam2world pick ... --model cam1.json

4. Visualiser / utiliser :

       cam2world viz   --cam cam1.jpg --layer ref.tif --pairs cam1_pairs.json --model cam1.json
       cam2world ortho --cam cam1.jpg --layer ref.tif --model cam1.json --out cam1_ortho.tif --max-dist 600
       cam2world map   --layer ref.tif --model cam1.json --uv 1234,2345 5000,4000

   `ortho` écrit la superposition (`cam1_ortho.tif`) et la photo projetée seule, transparente
   hors champ (`cam1_ortho_ortho_only.tif`). En `.tif`, ce sont des GeoTIFF dans le CRS de la
   couche, à glisser dans QGIS ; en `.png` ou `.jpg`, de simples images alignées sur la couche.
   `--roi col0,row0,col1,row1` limite la zone.

Deuxième caméra : mêmes commandes avec ses propres fichiers.

## Lire la figure
Grille verte = grille métrique au sol (pas affiché dans le titre), alignée sur l'axe optique et
centrée sur la caméra (`--grid-align north` pour est/nord), droite sur la couche par
construction, projetée dans l'image caméra avec perspective et distorsion. Ligne orange
pointillée = horizon marin du modèle (courbure terrestre incluse), triangles = horizon pointé :
s'ils ne coïncident pas, le modèle est faux. Contour orange sur la couche = bords gauche/droit de
l'image caméra au sol. Flèches magenta = erreur de reprojection ×10.

## Quels points pointer
Uniquement des repères fixes et au niveau de l'eau : rochers émergés à leur ligne de flottaison,
ligne d'eau des plages et des rives, bouées fixes, pontons. Pas de bateaux au mouillage : ils
évitent sur leur ancre de plusieurs mètres en quelques minutes. Évite la zone proche de
l'horizon (au-delà de ~20 fois la hauteur de la caméra, un pixel couvre plusieurs mètres).

## Plusieurs sites, même caméra : calibration jointe
Une seule focale et une seule distorsion pour tous les sites, une pose par site, tous les
points dans le même ajustement. C'est ce qui rend les internes identifiables quand chaque site
ne couvre qu'une partie de l'image.

    cam2world joint --out intrinsics.json --free-intr f,k1 --prior-h 20,10 --cross \
        --site cam1.jpg ref1.tif cam1_pairs.json 41.3405 9.2561 \
        --site cam2.jpg ref2.tif cam2_pairs.json \
        --site cam3.jpg ref3.tif cam3_pairs.json

### Calibration ultime : toutes les images de toutes les caméras
Une caméra fixe qui ne fait que tourner garde la même position d'une date à l'autre. On peut
donc partager trois niveaux : internes communs à toutes les images, position commune aux images
d'une même caméra, angles propres à chaque image.

    cam2world joint --out intrinsics.json --free-intr f,k1 --free-group Xc,Yc,Zc \
        --horizon-weight 3 --cross \
        --pairs runs/pairs_cam2/*_pairs.json --pairs runs/pairs_cam3/*_pairs.json

`--pairs` accepte les jokers du shell : l'image caméra et la couche de référence sont lues dans les
métadonnées écrites par `track`. Si elles manquent ou si les fichiers ont bougé, `--cam-of
'selection/{stem}.jpg'` reconstruit le chemin des images (`{stem}` = nom du JSON sans `_pairs`)
et `--layer ref.tif` impose la couche pour tout le monde. Le regroupement par caméra utilise
l'image de référence du transport ; à défaut, le **dossier** du fichier de paires
(`runs/pairs_cam2/` → caméra « pairs_cam2 »), ce qui convient si un dossier = une caméra.
`--site CAM COUCHE PAIRS [LAT LON]` reste disponible pour désigner les images une par une.

`--free-group Xc,Yc,Zc` rend la position commune ; `--free-pose` (défaut `yaw,pitch,roll` dès
qu'un `--free-group` est donné) fixe ce qui reste libre par image. Le regroupement par caméra
est automatique : `track` note dans chaque fichier de paires l'image de référence d'où les points
viennent, et toutes les images issues de la même référence forment une caméra. `--group NOM`
(répété dans l'ordre des `--site`) permet de l'imposer.

### Sortie par caméra avec fenêtre de validité
Avec `--moves interval.txt` (CSV `aoi,yyyymmdd,hhmm` des instants où chaque caméra a bougé),
`joint` écrit un `cam<AOI>_joint.json` par caméra : internes, position commune, et la liste de
ses images avec angles, qualité et surtout `valid_from` / `valid_to`, l'intervalle pendant lequel
cette pose est valable. La zone et la date sont lues dans le nom de l'image
(`..._YYYY-MMDD_AOI_HHMMSS...`), l'intervalle est celui qui contient cette date. Bornes ouvertes
(avant le premier mouvement, après le dernier) = `null`. `--out-dir` choisit le dossier.

La sortie console donne les internes, une position par caméra (avec lat/lon), puis un tableau des
angles par image en écart à la moyenne de sa caméra : c'est la mesure directe du micro-déplacement entre
deux dates. `--verbose` ajoute le rapport point par point.

(lat lon optionnels par site = a priori de position). Sorties : `intrinsics.json` (internes
partagés), un modèle complet par site (`cam1_joint.json`, ...), et avec `--cross` une validation
croisée : internes appris sur les autres sites, pose seule ajustée sur le site testé — si
l'erreur reste au niveau de l'ajustement joint, les internes généralisent. Pour un nouveau
site ensuite : `calib --set f=...,k1=...` (la commande exacte est imprimée).

Figures : `joint_residus_site0.png`, ... (une par site, comme `calib`) et, si tous les sites
partagent la même couche de référence, `joint_residus_groupe.png` : vue groupée sur la couche
seule, une couleur par site, sans grille ni étiquettes, avec l'erreur médiane de chaque site en
légende. `--fig autre.png` change le préfixe, `--fig ""` désactive.

## Sorties pour QGIS
Chaque modèle JSON contient `Xc`, `Yc` (mètres dans `crs_xy`, l'UTM local) **et** `lat`, `lon` en
degrés WGS84. En prime, un GeoJSON WGS84 prêt à glisser dans QGIS est écrit à côté :
`cam1.geojson` pour `calib`, `intrinsics_cameras.geojson` (toutes les caméras) pour `joint`. Il
contient un point par caméra, avec focale, hauteur, cap, champ et distorsion en attributs, plus
un polygone d'emprise au sol de chaque image. La commande `map` affiche aussi lat/lon.

## Séquence d'images : micro-déplacements de la caméra
Les paires pointées une fois sur une image de référence se transportent sur toutes les autres
images de la même zone. La transformation image→image est estimée sur les zones fixes (rochers,
côte) par points d'intérêt + RANSAC ; les points de la couche de référence ne changent jamais.

    cam2world track --ref cam1_t0.jpg --ref-pairs cam1_pairs.json \
        --cam cam1_t1.jpg cam1_t2.jpg cam1_t3.jpg --mode similarity --out-dir pairs/

Écrit `cam1_t1_pairs.json`, ... (mêmes `layer_px`, points caméra et horizon transportés, plus la
transformation utilisée en métadonnée). `--mode translation` si la caméra tremble sans tourner,
`similarity` (défaut) pour translation + rotation + échelle, `affine`/`homography` pour de plus
gros déplacements.

Vérification / retouche à la main : ajouter `--edit --layer ref.tif`, ou rouvrir un fichier avec
`pick`. Dans l'interface, touche `a` = **ajustement en bloc** : glisser translate tous les points
d'un coup, flèches = 1 px (Maj = 10 px), `[` `]` = rotation ∓0,05° (Maj ×10), `-` `+` = échelle,
`0` = annuler l'ajustement en cours. Les corrections s'appliquent aussi aux points d'horizon.
Touche `r` (ou bouton « Recalibrer ») : réestime la pose sur les points actuels et met à jour la
croix cyan « prédit » à droite — utile après avoir corrigé quelques points. Les paramètres
internes ne bougent jamais. Au démarrage, la pose est déjà celle de l'image en cours, pas celle
de la référence.
Hors du mode ajustement, **glisser un point le déplace individuellement** (sur la vue caméra comme sur la
vue de la couche) et le bouton « Tout supprimer » vide les paires et l'horizon.

Calibration de chaque image : ajouter `--model cam1.json`. Les internes de ce modèle (f, cx, cy,
k1..k3, p1, p2) sont **figés** — `track` ne réestime que la pose — et un modèle par image est écrit
à côté des paires, plus `track_cameras.geojson` et un tableau de dérive (Δcap, Δtangage, Δroulis,
Δposition) par rapport à la référence :

    cam2world track --ref cam1_t0.jpg --ref-pairs cam1_pairs.json --cam frames/*.jpg \
        --model cam1.json --out-dir runs/ --edit

`--free` choisit ce qui bouge (défaut `Xc,Yc,Zc,yaw,pitch,roll`) ; pour un support rigide qui ne
fait que tourner, `--free yaw,pitch,roll` est plus stable. Tout paramètre interne y est refusé.

## Marée
`--plane-z` (m) décale l'altitude du plan de référence dans le repère sol. Calibre sur des
points fixes (quais) avec le z du datum, puis utilise `--plane-z <niveau d'eau>` pour projeter
ce qui flotte. Rien à recalibrer.

## En Python
    from cam2world import CameraModel, GeoLayer
    m = CameraModel.load("cam1.json")
    layer = GeoLayer("ref.tif", metric_crs=32632)          # metric_crs = crs_xy_epsg du modèle
    P, ok = m.image_to_ground([[u, v]], z_plane=0.0)      # pixel -> mètres (X, Y, Z)
    colrow = layer.ground_to_pixel(P[:, :2])                # -> pixel de la couche
    uv, ok = m.project_xy(layer.pixel_to_ground([[c, r]]))  # couche -> pixel caméra