# cam2world — projeter les images d'une caméra fixe dans le monde réel

Une caméra fixe voit sa scène en perspective. cam2world estime où elle est et comment elle
regarde (position, hauteur, cap, tangage, roulis, focale, distorsion), puis **projette chaque
image vue de dessus, en coordonnées géographiques** : on obtient des images géoréférencées
superposables à une carte, et la position au sol de n'importe quel pixel.

Le cas prévu : vous avez **un dossier d'images** prises par une caméra fixe et **le polygone
de la zone** qu'elle photographie.

## Ce qu'il vous faut

- **Un dossier d'images d'une même caméra fixe.** Même taille d'image, même cadrage à quelques
  pixels près : les petits mouvements de la caméra d'une image à l'autre sont suivis et
  corrigés. Une caméra par projet ; les images d'une autre taille sont ignorées.
- **Le polygone de la zone**, en GeoJSON. Dans QGIS : *Couche > Créer une couche > Nouvelle
  couche temporaire en mémoire* (type Polygone), dessinez la zone, puis clic droit sur la couche
  *> Exporter > Sauvegarder les entités sous*, format GeoJSON, SCR EPSG:4326. Sans QGIS, le site
  geojson.io fait la même chose. Les Shapefile et GeoPackage sont lus si `fiona` est installé.
- **Une couche de référence** : une image géoréférencée de la zone vue de dessus, sur laquelle
  vous reconnaîtrez des détails de vos photos. En France elle est téléchargée automatiquement
  (photographies aériennes de l'IGN, jusqu'à 20 cm). Ailleurs, fournissez la vôtre avec
  `--layer` : orthophoto drone, image satellite, carte (GeoTIFF, JPEG2000, VRT, PNG ou JPEG avec
  fichier monde).
- **Une scène à peu près plane** et quelques dizaines de repères fixes visibles à la fois sur
  vos photos et sur la couche. Voir [Limites](#limites).

## Installation

    pip install -e .                     # installe la commande `cam2world` et ses dépendances
    sudo apt install python3-tk          # tkinter, pour l'interface de pointage (Linux)

Sans installation, `python -m cam2world ...` marche depuis la racine du dépôt (dépendances :
numpy scipy opencv-python-headless matplotlib pillow rasterio pyproj). Tests : `pip install
pytest && pytest`.

## Démarrage rapide

    cam2world init   --images photos/ --zone zone.geojson --project projet/
    cam2world pick   --project projet/
    cam2world calib  --project projet/
    cam2world apply  --project projet/

1. **`init`** vérifie les images, choisit l'image de référence (la première du dossier, ou
   `--ref nom.jpg` : prenez une image nette, par temps clair), copie la zone et récupère la couche
   de référence sur la zone élargie de 100 m (`--margin`). Avec votre propre couche :
   `--layer ma_couche.tif`.
2. **`pick`** ouvre l'image de référence à gauche et la couche à droite. Cliquez un détail sur
   l'image, puis le même détail sur la couche ; recommencez 20 à 40 fois. Voir
   [Réussir le pointage](#réussir-le-pointage).
3. **`calib`** estime la caméra et écrit `projet/calibration.png`. Regardez-la : chaque croix
   (point reprojeté) doit tomber sur son cercle (point cliqué). Voir
   [Contrôler la calibration](#contrôler-la-calibration).
4. **`apply`** traite tout le dossier : il repère le petit déplacement de chaque image par
   rapport à l'image de référence, réajuste la pose de la caméra pour cette image, et écrit sa
   projection vue de dessus, découpée sur la zone.

`cam2world status --project projet/` dit à tout moment où vous en êtes et quelle commande lancer.

### Ce que contient le dossier de projet

    projet/
      cam2world_project.json   les chemins du projet
      zone.geojson             la zone, en WGS84
      couche.tif               la couche de référence téléchargée
      reference_pairs.json     vos points                                   (pick)
      modele.json              la caméra : position, hauteur, angles, focale (calib)
      calibration.png          figure de contrôle                           (calib)
      images/NOM.json          la pose de la caméra pour chaque image       (apply)
      ortho/NOM.tif            chaque image vue de dessus, découpée sur la zone (apply)

Les fichiers de `ortho/` sont des GeoTIFF dans la projection de la couche, transparents hors de
la zone et hors du champ de la caméra : glissez-les dans QGIS, ils se posent au bon endroit.

Ajouter des images plus tard : déposez-les dans le dossier et relancez `apply`, seules les
nouvelles sont projetées. Si vous refaites le pointage ou la calibration, `apply` recalcule tout.

## Réussir le pointage

La qualité du résultat se joue ici.

- **Des repères fixes, au niveau du plan.** Angle de quai, pied de poteau, marquage au sol,
  rocher à sa ligne d'eau, bord de bassin. Jamais le sommet d'un objet (toit, mât, cime) : il
  n'est pas dans le plan et fausse tout. Pas d'objets qui bougent (véhicules, bateaux au
  mouillage).
- **Bien répartis** dans toute l'image, près et loin, à gauche et à droite. Des points tous
  alignés ou tous dans un coin ne suffisent pas.
- **Pas trop près de l'horizon** : au-delà d'environ 20 fois la hauteur de la caméra, un pixel
  couvre plusieurs mètres.
- **L'horizon, si on le voit.** Touche `h`, puis 5 à 10 clics le long de la ligne d'horizon
  marin, sur toute la largeur. C'est la contrainte la plus forte de l'image : elle fixe le
  tangage et le roulis et empêche la focale et la hauteur de dériver.

Interface : clic gauche image puis clic gauche couche ; molette = zoom ; clic droit maintenu =
déplacer ; glisser un point le corrige ; `u` annule, `s` sauve, `q` sauve et quitte.
`--ui mpl` ouvre une interface matplotlib de secours.

Une fois un premier modèle obtenu, `pick` affiche en cyan où il prédit chaque point sur la
couche : pratique pour compléter le pointage et repérer un clic faux.

## Contrôler la calibration

`calib` affiche l'erreur de reprojection (en pixels et en mètres) et écrit la figure
`calibration.png` :

- cercles jaunes = points cliqués, croix cyan = les mêmes points selon le modèle, flèches
  magenta = l'écart, grossi 10 fois ; carrés rouges = points rejetés comme aberrants ;
- grille verte = grille métrique au sol, droite sur la couche, déformée par la perspective
  dans l'image ;
- ligne orange pointillée = horizon prédit ; il doit passer sur l'horizon réel ;
- contour orange sur la couche = bords gauche et droit du champ de la caméra.

Si le résultat est mauvais, corrigez ou ajoutez des points et relancez. Si la calibration part
vers une solution absurde (caméra à 300 m de haut, focale énorme), donnez-lui ce que vous savez :

    cam2world calib --project projet/ --prior-latlon 43.2951,5.3740 --prior-sigma 10 \
                    --prior-h 12,3 --prior-f 3000,500

`--prior-latlon` = position approximative de la caméra et `--prior-sigma` son incertitude en
mètres ; `--prior-h` = hauteur et incertitude ; `--prior-f` = focale en pixels et incertitude.
`--prior-pos COL,ROW` donne la position en pixels de la couche, `--prior-xy X,Y` en mètres.

Options utiles : `--loo` (validation en retirant chaque point à son tour : l'erreur honnête),
`--compare-dist` (quels coefficients de distorsion sont justifiés), `--free` (paramètres
estimés, par défaut `f,Xc,Yc,Zc,yaw,pitch,roll,k1`), `--set f=3000,k1=-0.2` (imposer des
valeurs connues), `--bound Zc,2,50` (borner un paramètre).

## Projeter les images

`apply` enchaîne, pour chaque image du dossier :

1. le **suivi** : la transformation entre l'image de référence et cette image est estimée sur
   les détails fixes de la scène, et vos points sont transportés avec ;
2. la **pose** : position et angles sont réajustés sur ces points ; focale et distorsion,
   propres à l'appareil, restent celles de la calibration ;
3. la **projection**, découpée sur la zone, avec la part de la zone effectivement couverte.

Un tableau donne, image par image, l'écart de pose par rapport à la référence : c'est la mesure
du mouvement de la caméra.

Options : `--mode translation` si la caméra tremble sans tourner, `similarity` (défaut) pour
translation, rotation et zoom, `affine` ou `homography` pour de plus gros déplacements ;
`--free yaw,pitch,roll` si la caméra ne fait que pivoter sur un support rigide (plus stable) ;
`--max-dist 500` limite la distance projetée ; `--overwrite` refait tout ; `--no-ortho` s'arrête
aux poses.

**Plan de référence et marée.** La projection se fait sur un plan horizontal d'altitude
`--plane-z` (0 par défaut ; à donner à `init`). Sur l'eau, calibrez sur des repères fixes puis
projetez au niveau d'eau du moment : rien à recalibrer.

## La couche de référence

N'importe quel raster géoréférencé lisible par GDAL : GeoTIFF, JPEG2000, VRT, PNG ou JPEG avec
fichier monde, en couleurs, en niveaux de gris (ombrage de relief) ou à palette (carte scannée).

- **Repère sol** : toujours en mètres, X = est, Y = nord. Une couche en UTM garde sa projection ;
  toute autre (degrés, Web Mercator, Lambert, pieds...) est ramenée à la zone UTM locale, où les
  distances sont justes à mieux que 0,1 % près. Le cap est compté depuis le nord de cette grille.
- **Un modèle, plusieurs couches** : le modèle mémorise son repère sol. Un modèle calibré sur une
  couche sert tel quel pour projeter sur une autre, quelle que soit sa projection.
- **Image non géoréférencée** : ajoutez `--gsd 0.5` (mètres par pixel). Le repère devient local,
  sans coordonnées géographiques ni découpe sur la zone.
- La couche est chargée en entier en mémoire : au-delà de quelques centaines de millions de
  pixels, découpez-la autour de la zone avant de pointer.

### Télécharger une couche (France)

La Géoplateforme de l'IGN sert sans clé ni compte ses photographies aériennes (jusqu'à 20 cm) et
les modèles d'altitude LiDAR HD, sous Licence Ouverte Etalab 2.0. Toute réutilisation doit
créditer l'IGN.

    cam2world fetch --zone zone.geojson --margin 100 --out couche.tif
    cam2world fetch --center 43.2951,5.3740 --size 2000 --out couche.tif      # 2 km de côté
    cam2world fetch --bbox 5.36,43.29,5.38,43.30 --out couche.tif             # lon/lat min, lon/lat max
    cam2world fetch --like autre.tif --out couche.tif                         # même emprise qu'un raster

**Choisir la prise de vue.** L'IGN publie une couche par année. Si la plus récente ne convient
pas (reflets, ombres, travaux), `--all` les passe toutes en revue, écarte les vides et les
doublons, et écrit une planche-contact `apercu.jpg` pour les comparer d'un coup d'œil :

    cam2world fetch --zone zone.geojson --all --out-dir couches/ --preview-only   # regarder
    cam2world fetch --zone zone.geojson --all --out-dir couches/                  # télécharger

Sélections pour `--all`, à combiner par des virgules : `photos` (défaut), `irc` (infrarouge
couleur : l'eau y est sombre, la végétation ressort), `lidar` (relief LiDAR HD à 50 cm),
`pleiades` et `spot` (satellite), ou un fragment de nom de couche (`fetch --list ORTHO`).
Une couche d'altitudes est écrite en mètres avec, à côté, son ombrage `..._ombrage.tif` : c'est
lui qu'on passe à `--layer`.

**Le plus précis possible.** `--native-max 0.25` ne garde que les images annoncées à 20 cm, et
`--native` demande chaque couche sur sa grille d'origine, sans rééchantillonnage :

    cam2world fetch --zone zone.geojson --all photos,irc,lidar --native --native-max 0.25 --out-dir couches/

Autres options : `--res 0.4` allège les fichiers, `--format image/jpeg` accélère le
téléchargement, `--wms-layer` choisit une couche précise, `--url` vise un autre service WMS.

### Changer de couche en cours de route

Les modèles restent valables. Les points, eux, sont enregistrés en pixels de la couche :
`relayer` les convertit en gardant chacun au même endroit au sol.

    cam2world init    --images photos/ --zone zone.geojson --project projet2/ --layer nouvelle.tif
    cam2world relayer --pairs projet/reference_pairs.json --from projet/couche.tif --to nouvelle.tif \
                      --out projet2/reference_pairs.json

Deux sources n'ont jamais exactement le même calage : rouvrez ensuite les points avec
`pick --project projet2/`, glissez ceux qui sont décalés, et recalibrez.

## Sans projet : les commandes une par une

Chaque commande accepte ses fichiers explicitement, pour un traitement à la carte :

    cam2world pick  --cam a.jpg --layer couche.tif --pairs a_pairs.json [--model a.json]
    cam2world calib --cam a.jpg --layer couche.tif --pairs a_pairs.json --out a.json --loo --fig a.png
    cam2world viz   --cam a.jpg --layer couche.tif --pairs a_pairs.json --model a.json
    cam2world ortho --cam a.jpg --layer couche.tif --model a.json --out a_ortho.tif [--zone zone.geojson]
    cam2world map   --layer couche.tif --model a.json --uv 1234,2345 5000,4000

`ortho` écrit la superposition sur la couche (`a_ortho.tif`) et la photo projetée seule
(`a_ortho_ortho_only.tif`) ; `--zone` découpe sur un polygone, `--roi col0,row0,col1,row1` sur
une fenêtre, `--max-dist` limite la distance. `map` donne la position au sol et la
latitude/longitude de pixels de l'image.

## Aller plus loin

### Vérifier le suivi image par image

`apply` s'appuie sur `track`, utilisable seul pour contrôler ou retoucher les points transportés :

    cam2world track --ref photos/ref.jpg --ref-pairs projet/reference_pairs.json \
        --cam photos/*.jpg --model projet/modele.json --out-dir projet/images/ --edit

`--edit` ouvre chaque image dans l'interface. Touche `a` = **ajustement en bloc** : glisser
déplace tous les points d'un coup, flèches = 1 px (Maj = 10 px), `[` `]` = rotation, `-` `+` =
échelle, `0` = annuler l'ajustement en cours. Touche `r` = réajuster la pose sur les points
actuels. `apply --keep-pairs` conserve ensuite vos retouches.

### Plusieurs caméras ou plusieurs sites : calibration jointe

Quand le même modèle d'appareil est installé à plusieurs endroits, ou qu'une caméra a été
recalée à plusieurs dates, `joint` estime une seule focale et une seule distorsion pour toutes
les images, avec une pose par image. C'est ce qui rend ces paramètres fiables quand chaque
vue ne couvre qu'une partie de l'image.

    cam2world joint --out internes.json --free-intr f,k1 --cross \
        --pairs projetA/images/*_pairs.json --pairs projetB/images/*_pairs.json

`--free-group Xc,Yc,Zc` impose en plus une position commune aux images d'une même caméra (une
caméra qui ne fait que pivoter). `--cross` valide en apprenant les paramètres sur les autres
sites puis en les testant sur chacun. `--site CAM COUCHE PAIRS [LAT LON]` désigne les images une
par une. Pour réutiliser le résultat dans un projet : `calib --project projet/ --set f=...,k1=...`
(la commande exacte est affichée).

Avec `--moves fichier.csv` (lignes `zone,aaaammjj,hhmm` des instants où chaque caméra a bougé),
`joint` écrit par caméra la liste de ses poses avec leur intervalle de validité ; la zone et la
date sont lues dans le nom des images (`..._AAAA-MMJJ_ZONE_HHMMSS...`).

## Sorties pour un SIG

- `ortho/NOM.tif` : images projetées, GeoTIFF avec transparence.
- `modele.json` et `images/NOM.json` : position de la caméra en mètres (`Xc`, `Yc`, repère
  `crs_xy_epsg`) **et** en degrés (`lat`, `lon`), hauteur, angles, focale, distorsion.
- `modele.geojson`, `images/track_cameras.geojson` : un point par caméra avec ses paramètres en
  attributs, et le polygone de son champ au sol.

## En Python

    from cam2world import CameraModel, GeoLayer
    m = CameraModel.load("projet/modele.json")
    layer = GeoLayer("projet/couche.tif", metric_crs=32631)    # metric_crs = crs_xy_epsg du modèle
    P, ok = m.image_to_ground([[u, v]], z_plane=0.0)           # pixel -> mètres (X, Y, Z)
    lat, lon = layer.ground_to_latlon(*P[0, :2])               # -> degrés
    colrow = layer.ground_to_pixel(P[:, :2])                   # -> pixel de la couche
    uv, ok = m.project_xy(layer.pixel_to_ground([[c, r]]))     # couche -> pixel de l'image

## Limites

- **Le monde est supposé plat.** Chaque pixel est projeté sur un plan horizontal. Ce qui dépasse
  du plan (relief, bâtiments, arbres, mâts) est projeté trop loin, d'autant plus que la caméra
  est basse. cam2world convient à ce qui se passe au sol ou à la surface de l'eau.
- **La précision baisse avec la distance.** Près de l'horizon, un pixel couvre plusieurs mètres.
- **Une caméra fixe.** Les petits mouvements sont suivis ; un changement de cadrage ou de zoom
  demande un nouveau pointage, donc un nouveau projet.
- **La précision absolue est celle de la couche de référence** et de vos points : une couche
  mal calée donne des images projetées décalées d'autant.
- Le téléchargement automatique ne couvre que la France ; ailleurs, fournissez `--layer`.

## Compatibilité

`--sat` (ancien nom de `--layer`), `SatImage` (ancien nom de `GeoLayer`) et les fichiers de
points écrits avec les clés `sat_px` / `sat_image` restent acceptés. Le dépôt contient un
exemple de données : `img.jpg` (une image de caméra) et `sat.tif` (une couche de référence).
