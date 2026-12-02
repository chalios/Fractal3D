# Fractal3D

Explorateur **Mandelbrot / Julia en relief 3D**, en temps réel, entièrement calculé sur le GPU avec **Metal** (macOS, Apple Silicon).

L'ensemble de Mandelbrot ou de Julia est affiché comme un paysage : la hauteur est donnée par l'estimation de distance à l'ensemble. On peut le survoler, zoomer à l'infini (ou presque), s'y promener à la première personne, et exporter des images en très haute résolution.

## Fonctionnalités

- **Mandelbrot et Julia** en relief 3D, recalculés en direct à chaque déplacement ou zoom
- **Deux modes de vue** : *Orbite* (caméra libre autour du relief) et *Exploration* (marche à la première personne, avec gravité et saut)
- **Zoom profond jusqu'à ×10³⁰** grâce à la théorie des perturbations (orbite de référence en virgule fixe jusqu'à 448 bits, rebasing)
- **Rendu soigné** : normales et couleurs par pixel, ombres douces, MSAA 4×, suréchantillonnage fractal, maillage plus dense au centre
- **7 palettes** de couleurs, coloration par altitude ou par itérations
- **Rendu offline** : grille de relief jusqu'à 16384², jusqu'à 50 000 itérations, image jusqu'à 16K, export **HEIC**, PNG 16 bits ou TIFF 16 bits, avec barre de progression

## Prérequis

- Un Mac avec **Apple Silicon** (M1 ou supérieur) sous macOS 13 ou plus récent
- Les outils Swift : **Xcode** ou les *Command Line Tools* (`xcode-select --install`)

## Compilation

En ligne de commande :

```bash
swiftc -parse-as-library -O Fractal3D.swift -o Fractal3D
./Fractal3D
```

Ou avec Xcode : créer un projet *macOS > App* (SwiftUI), remplacer le contenu du fichier `*App.swift` par `Fractal3D.swift`, et supprimer `ContentView.swift`. Compiler en configuration *Release* pour de bonnes performances.

## Utilisation

### Mode Orbite

| Action | Effet |
| --- | --- |
| Glisser | Déplacer dans le plan complexe (ou tourner, selon le réglage « Souris ») |
| Clic droit ou ⌥ + glisser | L'inverse : tourner / déplacer |
| Molette ou pincement | Zoom fractal vers le curseur |
| ⌥ + molette, ou W / S (Z / S en AZERTY) | Rapprocher / éloigner la caméra |
| Flèches | Faire tourner la caméra |
| Double-clic | Zoom ×2 |
| ⇧ + clic (en Mandelbrot) | Ouvrir l'ensemble de Julia correspondant à ce point |
| E | Passer en mode Exploration |

### Mode Exploration

| Action | Effet |
| --- | --- |
| Clic dans la vue | Capturer la souris (regard) ; Échap la libère |
| ZQSD / WASD ou flèches | Marcher |
| ⇧ / Espace | Courir / sauter |
| Molette | Changer d'échelle (zoom fractal sur place) |
| E | Revenir en Orbite |

### Export haute qualité

Dans la section **« Export haute qualité »** du panneau latéral, choisir la résolution, la grille, le nombre d'itérations, les ombres et le format, puis cliquer sur **« Lancer le rendu offline… »**. L'export reprend exactement la vue courante (caméra, relief, palette, zoom).

Quelques repères : une grille de 16384² occupe environ 2 Go de mémoire GPU, et une image 16K environ 1 Go de RAM. Pour un premier essai, une image 8K avec une grille de 8192² donne une bonne idée des temps de calcul. Si l'encodeur HEIC refuse une image trop grande, l'application bascule sur du HEIC 8 bits, puis sur un PNG 16 bits.

## Limites

- Le zoom est limité à ×10³⁰ environ (limite de l'exposant de float32 côté GPU).
- Le nombre d'itérations en temps réel est plafonné à 10 000 ; l'export offline monte à 50 000.
- Les zones très riches en détails à fort zoom peuvent présenter un peu de bruit tant que la vue bouge : rester immobile une fraction de seconde permet à l'application de choisir une meilleure orbite de référence.

## Crédits

- **Idée originale** : M. Jean-Marie Saint-Jalm
- **Réalisation** : chalios et Claude (Anthropic)

## Licence

Voir le fichier [LICENSE.md](LICENSE.md).
