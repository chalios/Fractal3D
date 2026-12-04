// Fractal3D.swift  (v6)
// Explorateur Mandelbrot / Julia en relief 3D, temps réel, 100 % Metal.
// Deux modes de vue : ORBITE (vue d'ensemble) et EXPLORATION (marche à la 1ère personne).
// + RENDU OFFLINE : export d'image très haute qualité (HEIC / PNG 16 bits / TIFF 16 bits).
// + ZOOM PROFOND : jusqu'à ×10^30 environ grâce à la théorie des perturbations.
// + LUMIÈRE ET CIEL (v6) :
//     - ombres par lancer de rayon dans la carte de hauteur, pénombre physique (taille du soleil),
//       dithering, jusqu'à 128 pas en temps réel et 512 en rendu offline
//     - occlusion ambiante par horizons dans la carte de hauteur
//     - lumière déplaçable : soleil (azimut, élévation) ou lampe ponctuelle (+ distance)
//     - ciel réaliste : dégradé atmosphérique, crépuscule, disque solaire et halo, étoiles,
//       nuages procéduraux animés, lumière et ambiance qui suivent la hauteur du soleil
//
// Compilation en ligne de commande :
//   swiftc -parse-as-library -O Fractal3D.swift -o Fractal3D
//   ./Fractal3D
//
// Ou dans Xcode : nouveau projet macOS > App (SwiftUI), remplacer le contenu du
// fichier *App.swift par ce fichier (supprimer ContentView.swift).
//
// ORBITE
//   glisser                      déplacer dans le plan complexe (ou tourner, selon « Souris »)
//   clic droit / ⌥ + glisser     l'inverse (tourner / déplacer)
//   molette, pincement           zoom fractal vers le curseur
//   ⌥ + molette                  rapprocher / éloigner la caméra
//   W / S (Z / S en AZERTY)      rapprocher / éloigner la caméra
//   flèches                      faire tourner la caméra
//   double-clic                  zoom ×2 ; ⇧ + clic (Mandelbrot) : Julia en ce point
//   L + glisser                  déplacer la lumière (azimut / élévation)
//   E                            passer en mode exploration
// EXPLORATION
//   clic dans la vue             capture la souris (regard) ; Échap la libère
//   ZQSD / WASD ou flèches       marcher ; ⇧ courir ; Espace sauter
//   molette                      changer d'échelle (zoom fractal sur place)
//   L + souris                   déplacer la lumière
//   E                            revenir en orbite

import SwiftUI
import MetalKit
import simd
import QuartzCore
import CoreGraphics
import Darwin
import ImageIO
import UniformTypeIdentifiers

// CGAssociateMouseCursorPosition n'est pas visible depuis Swift avec certains SDK :
// on résout le symbole C à l'exécution (aucun effet si introuvable).
private typealias AssociateCursorFn = @convention(c) (UInt32) -> Int32
private let associateCursor: AssociateCursorFn? = {
    guard let handle = dlopen(nil, RTLD_NOW),
          let sym = dlsym(handle, "CGAssociateMouseCursorPosition") else { return nil }
    return unsafeBitCast(sym, to: AssociateCursorFn.self)
}()

// Zoom minimal : en dessous, float32 ne représente plus les écarts (exposant limité à ~1e-38)
let minViewSize = 1e-30

// MARK: - Shaders Metal (compilés à l'exécution)

let metalSource = """
#include <metal_stdlib>
using namespace metal;

struct ComputeParams {
    float centerX;
    float centerY;
    float juliaX;
    float juliaY;
    float viewSize;
    int   maxIter;
    float bailout;
    int   mode;        // 0 = Mandelbrot, 1 = Julia
    int   heightMode;  // 0 = estimation de distance, 1 = itérations lissées
    float exponent;
    int   gridSize;
    float warpA;       // densité de grille au centre (0 = uniforme)
    int   ssaa;        // suréchantillonnage : ssaa x ssaa échantillons par texel
    int   cycle;       // 1 = détection de cycles (intérieur rapide)
    int   originX;     // origine de la tuile calculée (rendu offline)
    int   originY;
    int   perturb;     // 1 = zoom profond (théorie des perturbations)
    int   refLen;      // nombre de points de l'orbite de référence
    float logViewSize; // log(viewSize), calculé en double côté CPU
    float refOffX;     // décalage du point de référence par rapport au centre de la vue
    float refOffY;
    int   refSerial;   // numéro de version de l'orbite (comparaison côté CPU)
};

struct RenderParams {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4   eye;
    float4   fogColor;
    float4   lightDir;     // xyz : direction vers le soleil / la lampe ; w : distance de la lampe
    float4   lightColor;   // rgb : intensité ; a : type (0 soleil, 1 lampe)
    float4   skyA;         // x : ciel réaliste, y : nuages, z : couverture, w : temps (s)
    float4   skyB;         // x : rayon angulaire du soleil (rad), y : tan(rayon) = douceur des ombres
    float    heightScale;
    int      gridSize;
    int      palette;
    int      colorMode;    // 0 = par itérations (cyclique), 1 = par altitude
    float    colorFreq;
    float    colorOffset;
    float    fogStart;
    float    fogEnd;
    float    warpA;
    int      shadowSteps;
    float    maxIterF;
    int      aoLevel;      // 0 = aucune, 1 = normale, 2 = haute
};

struct ChunkParams {
    uint originX;
    uint originY;
    uint cells;
    uint pad;
};

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Déformation de la grille : plus dense autour du centre (là où se trouve la caméra).
// s dans [-1,1]  ->  coordonnée monde dans [-1,1]
inline float warpF(float s, float a) {
    return (1.0 - a) * s + a * s * fabs(s);
}

// Fonction inverse : coordonnée monde -> paramètre de grille
inline float unwarpF(float x, float a) {
    if (a < 1e-4) return x;
    float b = 1.0 - a;
    float s = (-b + sqrt(b * b + 4.0 * a * fabs(x))) / (2.0 * a);
    return x < 0.0 ? -s : s;
}

// ---------------------------------------------------------------------------
// Évaluation de la fractale en un point : (hauteur, itération lissée, intérieur)
//   pos : position absolue (mode standard)
//   off : écart du pixel à l'orbite de référence (mode perturbation)
// ---------------------------------------------------------------------------
float3 evalPoint(float2 pos, float2 off,
                 constant ComputeParams &p,
                 device const float2 *refPts)
{
    bool mandel = (p.mode == 0);
    float B2 = p.bailout * p.bailout;
    int   i  = 0;
    float r2 = 0.0;
    float2 dz   = mandel ? float2(0.0) : float2(1.0, 0.0);   // dérivée
    float2 oneS = mandel ? float2(1.0, 0.0) : float2(0.0);   // terme "+1" (mis à l'échelle)
    float dzLog = 0.0;                                       // dérivée vraie = dz * exp(dzLog)
    bool skip = false;

    if (p.perturb == 0) {
        // ---- Mode standard : itération directe en float32 ----
        float2 z = mandel ? float2(0.0) : pos;
        float2 c = mandel ? pos : float2(p.juliaX, p.juliaY);

        // Test rapide cardioïde / bulbe principal (Mandelbrot uniquement)
        if (mandel) {
            float xq = pos.x - 0.25;
            float q  = xq * xq + pos.y * pos.y;
            float xb = pos.x + 1.0;
            skip = (q * (q + xq) <= 0.25 * pos.y * pos.y) ||
                   (xb * xb + pos.y * pos.y <= 0.0625);
        }

        if (!skip) {
            float2 zs = z;          // point de référence pour la détection de cycles (Brent)
            int nextSave = 16;
            for (; i < p.maxIter; i++) {
                r2 = dot(z, z);
                if (r2 > B2) break;
                dz = 2.0 * cmul(z, dz) + oneS;   // dérivée (multiplication complexe)
                z  = cmul(z, z) + c;
                if (p.cycle != 0) {
                    float2 df = z - zs;
                    if (dot(df, df) < 1e-11) { i = p.maxIter; break; }   // orbite périodique : intérieur
                    if (i == nextSave) { zs = z; nextSave += nextSave; }
                }
            }
        }
    } else {
        // ---- Mode perturbation : on n'itère que l'écart delta à l'orbite de référence ----
        //   z_n = Z_m + d   avec   d' = 2 Z_m d + d^2 + dc
        float2 ref0 = refPts[0];
        float2 d  = mandel ? float2(0.0) : off;
        float2 dc = mandel ? off : float2(0.0);
        int m = 0;
        int last = p.refLen - 1;
        float2 zs = ref0 + d;
        int nextSave = 16;
        for (; i < p.maxIter; i++) {
            float2 Z  = refPts[m];
            float2 zf = Z + d;
            r2 = dot(zf, zf);
            if (r2 > B2) break;

            // Rebasing : si |z| < |d| ou fin de l'orbite, on repart de l'origine de la référence
            if (r2 < dot(d, d) || m >= last) {
                d = zf - ref0;
                m = 0;
                Z = ref0;
            }

            if (p.cycle != 0 && i > 0) {
                float2 df = zf - zs;
                if (dot(df, df) < 1e-11) { i = p.maxIter; break; }
                if (i == nextSave) { zs = zf; nextSave += nextSave; }
            }

            dz = 2.0 * cmul(zf, dz) + oneS;
            float ml = max(fabs(dz.x), fabs(dz.y));
            if (ml > 1e15) {            // renormalisation : évite le débordement de float32
                dz   *= 1e-15;
                oneS *= 1e-15;
                dzLog += 34.538776;
            }
            d = 2.0 * cmul(Z, d) + cmul(d, d) + dc;
            m += 1;
        }
    }

    float h = 0.0;
    float mu = float(p.maxIter);
    float inside = 1.0;

    if (!skip && i < p.maxIter) {
        float r = sqrt(r2);
        mu = float(i) + 1.0 - log2(log(r) / log(p.bailout));
        float t;
        if (p.heightMode == 0) {
            // t = 4 * distance / viewSize, calculé en échelle logarithmique
            float lg = log(0.5 * r * log(r)) - log(max(length(dz), 1e-30)) - dzLog
                       - p.logViewSize + 1.3862944;
            float tt = exp(lg);
            t = isnan(tt) ? 0.0 : clamp(tt, 0.0, 1.0);
        } else {
            t = 1.0 - clamp(log(1.0 + max(mu, 0.0)) / log(1.0 + float(p.maxIter)), 0.0, 1.0);
        }
        h = -pow(t, p.exponent);
        inside = 0.0;
    }
    return float3(h, mu, inside);
}

// ---------------------------------------------------------------------------
// Carte de hauteur (rg32Float) : r = hauteur, g = itération lissée
// (g >= maxIter - 0.5  <=>  intérieur de l'ensemble)
// ---------------------------------------------------------------------------
kernel void fractalHeight(constant ComputeParams &p [[buffer(0)]],
                          device const float2 *refOrbit [[buffer(1)]],
                          texture2d<float, access::write> outTex [[texture(0)]],
                          uint2 tid [[thread_position_in_grid]])
{
    uint n = uint(p.gridSize);
    uint2 gid = tid + uint2(uint(p.originX), uint(p.originY));
    if (gid.x >= n || gid.y >= n) return;

    float ds  = 2.0 / float(n - 1);
    float sx0 = float(gid.x) * ds - 1.0;
    float sy0 = float(gid.y) * ds - 1.0;

    int N = max(p.ssaa, 1);
    float hSum = 0.0;
    float muSum = 0.0;
    int outCount = 0;
    float2 refOff = float2(p.refOffX, p.refOffY);
    for (int jy = 0; jy < N; jy++) {
        for (int jx = 0; jx < N; jx++) {
            float ox = (float(jx) + 0.5) / float(N) - 0.5;
            float oy = (float(jy) + 0.5) / float(N) - 0.5;
            float2 w = float2(warpF(sx0 + ox * ds, p.warpA),
                              warpF(sy0 + oy * ds, p.warpA));
            float2 off = 0.5 * w * p.viewSize;                       // écart au centre de la vue
            float2 pos = float2(p.centerX, p.centerY) + off;
            float3 e = evalPoint(pos, off - refOff, p, refOrbit);    // écart à la référence
            hSum += e.x;
            if (e.z < 0.5) { muSum += e.y; outCount += 1; }
        }
    }
    float h  = hSum / float(N * N);
    float mu = (outCount > 0) ? (muSum / float(outCount)) : float(p.maxIter);

    outTex.write(float4(h, mu, 0.0, 0.0), gid);
}

// ---------------------------------------------------------------------------
// Palettes (5 points de couleur, interpolés)
// ---------------------------------------------------------------------------
float3 palette(int idx, float t) {
    float3 c[5];
    switch (idx) {
        case 0: // Terre
            c[0] = float3(0.00, 0.00, 0.35); c[1] = float3(0.00, 0.45, 0.60);
            c[2] = float3(0.20, 0.60, 0.25); c[3] = float3(0.70, 0.65, 0.35);
            c[4] = float3(0.95, 0.95, 0.90); break;
        case 1: // Feu
            c[0] = float3(0.00, 0.00, 0.00); c[1] = float3(0.50, 0.05, 0.00);
            c[2] = float3(0.95, 0.35, 0.00); c[3] = float3(1.00, 0.80, 0.10);
            c[4] = float3(1.00, 1.00, 0.85); break;
        case 2: // Océan
            c[0] = float3(0.00, 0.02, 0.10); c[1] = float3(0.00, 0.20, 0.50);
            c[2] = float3(0.00, 0.50, 0.80); c[3] = float3(0.40, 0.85, 0.95);
            c[4] = float3(0.95, 1.00, 1.00); break;
        case 3: // Arc-en-ciel
            c[0] = float3(0.90, 0.10, 0.20); c[1] = float3(0.95, 0.80, 0.10);
            c[2] = float3(0.10, 0.80, 0.30); c[3] = float3(0.10, 0.50, 0.95);
            c[4] = float3(0.60, 0.20, 0.85); break;
        case 4: // Néon
            c[0] = float3(0.02, 0.00, 0.10); c[1] = float3(0.30, 0.00, 0.60);
            c[2] = float3(0.90, 0.10, 0.60); c[3] = float3(1.00, 0.70, 0.20);
            c[4] = float3(0.40, 1.00, 0.90); break;
        case 5: // Noir & blanc
            c[0] = float3(0.02); c[1] = float3(0.25); c[2] = float3(0.50);
            c[3] = float3(0.75); c[4] = float3(1.00); break;
        default: // Aurore
            c[0] = float3(0.00, 0.10, 0.15); c[1] = float3(0.00, 0.50, 0.40);
            c[2] = float3(0.40, 0.90, 0.50); c[3] = float3(0.70, 0.50, 0.90);
            c[4] = float3(0.95, 0.90, 1.00); break;
    }
    float x = clamp(t, 0.0, 1.0) * 4.0;
    int k = min(int(floor(x)), 3);
    return mix(c[k], c[k + 1], x - float(k));
}

// ---------------------------------------------------------------------------
// Ciel : bruit, dégradé atmosphérique
// ---------------------------------------------------------------------------
inline float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

inline float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

inline float fbm(float2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + 17.0;
        a *= 0.5;
    }
    return v;
}

// Couleur du ciel sans soleil ni nuages : dégradé jour/nuit + teinte chaude au crépuscule
inline float3 skyBase(float3 dir, float3 sun)
{
    float sunH = sun.y;
    float day = smoothstep(-0.18, 0.18, sunH);
    float k = pow(1.0 - clamp(dir.y, 0.0, 1.0), 3.0);        // 1 à l'horizon, 0 au zénith
    float3 zen = mix(float3(0.004, 0.007, 0.025), float3(0.10, 0.28, 0.70), day);
    float3 hor = mix(float3(0.015, 0.025, 0.06), float3(0.64, 0.79, 0.96), day);
    float3 col = mix(zen, hor, k);

    // Crépuscule : teinte chaude du côté du soleil
    float tw = 1.0 - smoothstep(0.0, 0.35, fabs(sunH + 0.05));
    float2 hd = normalize(dir.xz + 1e-5);
    float2 sd = normalize(sun.xz + 1e-5);
    float side = pow(max(dot(hd, sd), 0.0), 2.0);
    float3 warm = float3(1.0, 0.42, 0.15);
    col = mix(col, warm, tw * side * pow(k, 0.6) * 0.85);
    col = mix(col, col * float3(1.0, 0.8, 0.7), tw * (1.0 - side) * 0.3 * k);
    return col;
}

struct SkyOut {
    float4 position [[position]];
    float2 ndc;
};

// Triangle plein écran, à la profondeur maximale
vertex SkyOut skyVertex(uint vid [[vertex_id]])
{
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    SkyOut o;
    o.position = float4(p, 1.0, 1.0);
    o.ndc = p;
    return o;
}

fragment float4 skyFragment(SkyOut in [[stage_in]],
                            constant RenderParams &r [[buffer(0)]])
{
    float4 pw = r.invViewProj * float4(in.ndc, 1.0, 1.0);
    float3 dir = normalize(pw.xyz / pw.w - r.eye.xyz);
    float3 sun = normalize(r.lightDir.xyz);

    float3 col = skyBase(dir, sun);
    float dayK = smoothstep(-0.05, 0.12, sun.y);
    float above = smoothstep(-0.02, 0.03, dir.y);

    // Soleil : disque et halo
    float cosT = dot(dir, sun);
    float rad = max(r.skyB.x, 0.004);
    float disc = smoothstep(cos(rad * 1.3), cos(rad), cosT);
    float glow = pow(max(cosT, 0.0), 28.0) * 0.35 + pow(max(cosT, 0.0), 6.0) * 0.10;
    float3 sunCol = mix(float3(1.0, 0.45, 0.16), float3(1.0, 0.96, 0.88), smoothstep(0.0, 0.45, sun.y));
    col += sunCol * (disc * 4.0 + glow) * dayK * above;

    // Étoiles (de nuit)
    float night = 1.0 - smoothstep(-0.25, 0.02, sun.y);
    if (night > 0.01 && dir.y > 0.0) {
        float2 sg = float2(atan2(dir.z, dir.x), asin(clamp(dir.y, -1.0, 1.0))) * 90.0;
        float2 cell = floor(sg);
        float h = hash21(cell);
        float2 f = fract(sg) - 0.5;
        float star = step(0.993, h) * smoothstep(0.30, 0.0, length(f));
        col += float3(star) * night * smoothstep(0.0, 0.2, dir.y);
    }

    // Nuages procéduraux
    if (r.skyA.y > 0.5 && dir.y > 0.0) {
        float2 uv = dir.xz / (dir.y + 0.18) * 1.6 + float2(r.skyA.w * 0.012, r.skyA.w * 0.006);
        float cover = clamp(r.skyA.z, 0.0, 1.0);
        float f1 = fbm(uv);
        float dens = smoothstep(1.0 - cover, 1.0 - cover + 0.28, f1);
        if (dens > 0.001) {
            // Éclairage : on compare la densité vers le soleil
            float2 sdir = normalize(sun.xz + 1e-5);
            float f2 = fbm(uv + sdir * 0.12);
            float lit = clamp(0.5 + (f1 - f2) * 3.0, 0.0, 1.0);
            float3 cloudCol = mix(float3(0.50, 0.55, 0.66), float3(1.0, 0.98, 0.95), lit);
            cloudCol *= mix(float3(1.0, 0.62, 0.42), float3(1.0), smoothstep(0.0, 0.4, sun.y));
            cloudCol *= 0.08 + 0.92 * dayK;
            float fade = smoothstep(0.0, 0.22, dir.y);
            col = mix(col, cloudCol, dens * fade * 0.95);
        }
    }
    return float4(saturate(col), 1.0);
}

// ---------------------------------------------------------------------------
// Maillage : un sommet par texel de la carte de hauteur
// ---------------------------------------------------------------------------
struct VOut {
    float4 position [[position]];
    float3 world;
    float2 grid;     // coordonnées de grille (flottantes) pour l'échantillonnage par pixel
};

inline VOut makeVertex(uint gx, uint gy,
                       constant RenderParams &r,
                       texture2d<float, access::read> tex)
{
    uint n = uint(r.gridSize);
    float ds = 2.0 / float(n - 1);
    float h = tex.read(uint2(gx, gy)).x;
    float3 world = float3(warpF(float(gx) * ds - 1.0, r.warpA),
                          h * r.heightScale,
                          -warpF(float(gy) * ds - 1.0, r.warpA));
    VOut o;
    o.position = r.viewProj * float4(world, 1.0);
    o.world    = world;
    o.grid     = float2(float(gx), float(gy));
    return o;
}

// Rendu temps réel : maillage indexé complet
vertex VOut meshVertex(uint vid [[vertex_id]],
                       constant RenderParams &r [[buffer(0)]],
                       texture2d<float, access::read> tex [[texture(0)]])
{
    uint n = uint(r.gridSize);
    return makeVertex(vid % n, vid / n, r, tex);
}

// Rendu offline : maillage découpé en blocs (chunks) de ch.cells x ch.cells cases
vertex VOut meshVertexChunk(uint vid [[vertex_id]],
                            constant RenderParams &r [[buffer(0)]],
                            constant ChunkParams &ch [[buffer(1)]],
                            texture2d<float, access::read> tex [[texture(0)]])
{
    uint n   = uint(r.gridSize);
    uint row = ch.cells + 1;
    uint gx  = min(ch.originX + (vid % row), n - 1);
    uint gy  = min(ch.originY + (vid / row), n - 1);
    return makeVertex(gx, gy, r, tex);
}

fragment float4 meshFragment(VOut in [[stage_in]],
                             constant RenderParams &r [[buffer(0)]],
                             texture2d<float> tex [[texture(0)]])
{
    constexpr sampler smp(coord::normalized, filter::linear, address::clamp_to_edge);

    float n  = float(r.gridSize);
    float ds = 2.0 / (n - 1.0);
    float px = 1.0 / n;
    float hs = r.heightScale;
    float2 uv = (in.grid + 0.5) / n;

    // Valeurs interpolées par pixel
    float4 c  = tex.sample(smp, uv);
    float  hl = tex.sample(smp, uv - float2(px, 0.0)).x;
    float  hr = tex.sample(smp, uv + float2(px, 0.0)).x;
    float  hd = tex.sample(smp, uv - float2(0.0, px)).x;
    float  hu = tex.sample(smp, uv + float2(0.0, px)).x;

    // Normale par différences finies, en tenant compte de la déformation de grille
    float2 s = in.grid * ds - 1.0;
    float dxw = warpF(s.x + ds, r.warpA) - warpF(s.x - ds, r.warpA);
    float dzw = -(warpF(s.y + ds, r.warpA) - warpF(s.y - ds, r.warpA));
    float dydx = (hr - hl) * hs / dxw;
    float dydz = (hu - hd) * hs / dzw;
    float3 N = normalize(float3(-dydx, 1.0, -dydz));

    // Intérieur de l'ensemble : itération lissée au maximum
    float inside = smoothstep(r.maxIterF - 1.0, r.maxIterF - 0.5, c.y);

    // Couleur par pixel
    float t;
    if (r.colorMode == 0) {
        t = 0.5 - 0.5 * cos(6.2831853 * (c.y * r.colorFreq + r.colorOffset));
    } else {
        t = clamp(1.0 + c.x, 0.0, 1.0);
    }
    float3 base = palette(r.palette, t);
    base = mix(base, float3(0.02, 0.02, 0.03), inside);

    // ---- Lumière : soleil (direction) ou lampe ponctuelle ----
    bool skyOn = (r.skyA.x > 0.5);
    bool lamp  = (r.lightColor.w > 0.5);
    float3 sunDir = normalize(r.lightDir.xyz);
    float3 L = sunDir;
    float tMax = 3.0;
    float att = 1.0;
    if (lamp) {
        float3 dl = sunDir * r.lightDir.w - in.world;
        float dist = max(length(dl), 1e-3);
        L = dl / dist;
        tMax = dist;
        att = clamp((r.lightDir.w * r.lightDir.w) / max(dist * dist, 0.04), 0.0, 4.0);
    }
    float3 V = normalize(r.eye.xyz - in.world);
    float3 H = normalize(L + V);
    float ndl = dot(N, L);

    // Bruit d'entrelacement (transforme les bandes en grain fin)
    float jitter = fract(52.9829189 * fract(dot(in.position.xy, float2(0.06711056, 0.00583715))));

    // ---- Ombres : lancer de rayon dans la carte de hauteur ----
    // Pas géométriques, pénombre physique : visibilité = clamp(0.5 + 0.5 * d / (tan(rayon) * t))
    float shadow = 1.0;
    if (r.shadowSteps > 0 && ndl > 0.0) {
        float3 ro = in.world + N * 0.0012;
        float soft = max(r.skyB.y, 0.002);
        float t0 = 0.003;
        float g = pow(max(tMax / t0, 2.0), 1.0 / float(r.shadowSteps));
        float tr = t0 * (1.0 + (g - 1.0) * jitter);
        for (int i = 0; i < r.shadowSteps; i++) {
            float3 p = ro + L * tr;
            if (p.y > 0.0 || fabs(p.x) > 1.0 || fabs(p.z) > 1.0 || tr > tMax) break;   // hauteur max = 0
            float2 sp  = float2(unwarpF(p.x, r.warpA), unwarpF(-p.z, r.warpA));
            float2 uvs = ((sp + 1.0) / ds + 0.5) / n;
            float hT = tex.sample(smp, uvs, level(0)).x * hs;
            float d  = p.y - hT;
            shadow = min(shadow, clamp(0.5 + 0.5 * d / (soft * tr), 0.0, 1.0));
            if (shadow < 0.005) break;
            tr *= g;
        }
        shadow = shadow * shadow * (3.0 - 2.0 * shadow);
    }

    // ---- Occlusion ambiante par horizons dans la carte de hauteur ----
    float ao = 1.0;
    if (r.aoLevel > 0) {
        int dirs  = (r.aoLevel == 1) ? 6 : 10;
        int steps = (r.aoLevel == 1) ? 4 : 6;
        float vis = 0.0;
        for (int j = 0; j < dirs; j++) {
            float a = (float(j) + jitter) * 6.2831853 / float(dirs);
            float2 dd = float2(cos(a), sin(a));                      // direction (x, z)
            float planeSlope = dd.x * dydx + dd.y * dydz;            // pente du plan tangent
            float maxS = -1000.0;
            float rr = 0.006;
            for (int k = 0; k < steps; k++) {
                float2 xz = in.world.xz + dd * rr;
                if (fabs(xz.x) > 1.0 || fabs(xz.y) > 1.0) break;
                float2 sp  = float2(unwarpF(xz.x, r.warpA), unwarpF(-xz.y, r.warpA));
                float2 uvs = ((sp + 1.0) / ds + 0.5) / n;
                float hT = tex.sample(smp, uvs, level(0)).x * hs;
                maxS = max(maxS, (hT - in.world.y) / rr);
                rr *= 2.0;
            }
            float rel = max(maxS - planeSlope, 0.0);
            float sh = rel / sqrt(1.0 + rel * rel);                  // sin de l'angle d'horizon
            vis += 1.0 - sh;
        }
        ao = pow(clamp(vis / float(dirs), 0.0, 1.0), 1.5);
    }

    // ---- Couleurs de lumière et d'ambiance ----
    float3 lightCol = r.lightColor.rgb * att;
    float3 ambCol = float3(0.25);
    if (skyOn) {
        float sH = sunDir.y;
        float dayK = smoothstep(-0.05, 0.12, sH);
        float3 sunTint = mix(float3(1.0, 0.50, 0.22), float3(1.0, 0.97, 0.92), smoothstep(0.0, 0.5, sH));
        if (!lamp) lightCol *= sunTint * dayK;
        float3 skyAmb = 0.6 * skyBase(float3(0.0, 1.0, 0.0), sunDir)
                      + 0.4 * skyBase(normalize(float3(1.0, 0.15, 0.0)), sunDir);
        ambCol = skyAmb * 0.75;
    }

    float diff = max(ndl, 0.0) * shadow;
    float spec = pow(max(dot(N, H), 0.0), 40.0) * 0.25 * shadow;
    float amb  = (0.75 + 0.45 * N.y) * ao;

    float3 col = base * (ambCol * amb + lightCol * 0.85 * diff) + lightCol * spec;

    // Brouillard (mode exploration) : masque aussi le bord de la carte
    if (r.fogEnd > r.fogStart) {
        float d = length(r.eye.xyz - in.world);
        float3 fogCol = r.fogColor.rgb;
        if (skyOn) {
            float3 vd = normalize(in.world - r.eye.xyz);
            fogCol = skyBase(normalize(float3(vd.x, 0.04, vd.z)), sunDir);
        }
        col = mix(col, fogCol, smoothstep(r.fogStart, r.fogEnd, d));
    }
    return float4(col, 1.0);
}
"""

// MARK: - Structures partagées CPU / GPU (même disposition mémoire que le MSL)

struct ComputeParams: Equatable {
    var centerX: Float
    var centerY: Float
    var juliaX: Float
    var juliaY: Float
    var viewSize: Float
    var maxIter: Int32
    var bailout: Float
    var mode: Int32
    var heightMode: Int32
    var exponent: Float
    var gridSize: Int32
    var warpA: Float
    var ssaa: Int32
    var cycle: Int32
    var originX: Int32
    var originY: Int32
    var perturb: Int32
    var refLen: Int32
    var logViewSize: Float
    var refOffX: Float
    var refOffY: Float
    var refSerial: Int32
}

struct RenderParams {
    var viewProj: simd_float4x4
    var invViewProj: simd_float4x4
    var eye: SIMD4<Float>
    var fogColor: SIMD4<Float>
    var lightDir: SIMD4<Float>
    var lightColor: SIMD4<Float>
    var skyA: SIMD4<Float>
    var skyB: SIMD4<Float>
    var heightScale: Float
    var gridSize: Int32
    var palette: Int32
    var colorMode: Int32
    var colorFreq: Float
    var colorOffset: Float
    var fogStart: Float
    var fogEnd: Float
    var warpA: Float
    var shadowSteps: Int32
    var maxIterF: Float
    var aoLevel: Int32
}

struct ChunkParams {
    var originX: UInt32
    var originY: UInt32
    var cells: UInt32
    var pad: UInt32
}

// MARK: - Arithmétique en virgule fixe multi-précision
//
// Valeur = ± (limbes little-endian) / 2^(64·(n-1)) : le limbe n-1 est la partie entière,
// les limbes 0..n-2 sont la partie fractionnaire. n varie de 2 à 8 (jusqu'à 448 bits fractionnaires).

struct HPFixed: Equatable {
    var l = SIMD8<UInt64>(repeating: 0)
    var neg = false

    init() {}

    /// Conversion exacte depuis un Double (|d| < 1e18).
    init(_ d: Double, n: Int) {
        guard d.isFinite else { return }
        neg = d < 0
        let a = abs(d)
        guard a < 1.0e18 else { return }
        let ip = a.rounded(.down)
        l[n - 1] = UInt64(ip)
        var f = a - ip
        var k = n - 2
        while k >= 0 {
            f *= 18446744073709551616.0          // 2^64
            let fl = f.rounded(.down)
            l[k] = UInt64(fl)
            f -= fl
            k -= 1
        }
    }

    func toDouble(n: Int) -> Double {
        var d = Double(l[n - 1])
        let scale = 1.0 / 18446744073709551616.0
        var s = scale
        var k = n - 2
        while k >= 0 {
            d += Double(l[k]) * s
            s *= scale
            k -= 1
        }
        return neg ? -d : d
    }

    /// Réduit la précision de n0 limbes à n limbes (n <= n0) en supprimant les limbes de poids faible.
    func reduced(from n0: Int, to n: Int) -> HPFixed {
        var r = HPFixed()
        let shift = n0 - n
        for k in 0..<n { r.l[k] = l[k + shift] }
        r.neg = neg
        return r
    }

    // --- Magnitudes ---

    private static func magAdd(_ a: SIMD8<UInt64>, _ b: SIMD8<UInt64>, _ n: Int) -> SIMD8<UInt64> {
        var r = SIMD8<UInt64>(repeating: 0)
        var carry: UInt64 = 0
        for i in 0..<n {
            let (s1, c1) = a[i].addingReportingOverflow(b[i])
            let (s2, c2) = s1.addingReportingOverflow(carry)
            r[i] = s2
            carry = (c1 ? 1 : 0) + (c2 ? 1 : 0)
        }
        return r
    }

    private static func magSub(_ a: SIMD8<UInt64>, _ b: SIMD8<UInt64>, _ n: Int) -> SIMD8<UInt64> {
        var r = SIMD8<UInt64>(repeating: 0)
        var borrow: UInt64 = 0
        for i in 0..<n {
            let (s1, c1) = a[i].subtractingReportingOverflow(b[i])
            let (s2, c2) = s1.subtractingReportingOverflow(borrow)
            r[i] = s2
            borrow = (c1 ? 1 : 0) + (c2 ? 1 : 0)
        }
        return r
    }

    private static func magCmp(_ a: SIMD8<UInt64>, _ b: SIMD8<UInt64>, _ n: Int) -> Int {
        var i = n - 1
        while i >= 0 {
            if a[i] != b[i] { return a[i] < b[i] ? -1 : 1 }
            i -= 1
        }
        return 0
    }

    // --- Opérations signées ---

    static func add(_ a: HPFixed, _ b: HPFixed, n: Int) -> HPFixed {
        var r = HPFixed()
        if a.neg == b.neg {
            r.l = magAdd(a.l, b.l, n)
            r.neg = a.neg
        } else {
            let c = magCmp(a.l, b.l, n)
            if c == 0 { return r }
            if c > 0 {
                r.l = magSub(a.l, b.l, n)
                r.neg = a.neg
            } else {
                r.l = magSub(b.l, a.l, n)
                r.neg = b.neg
            }
        }
        return r
    }

    static func negated(_ a: HPFixed) -> HPFixed {
        var r = a
        r.neg.toggle()
        return r
    }

    static func sub(_ a: HPFixed, _ b: HPFixed, n: Int) -> HPFixed {
        return add(a, negated(b), n: n)
    }

    static func mul(_ a: HPFixed, _ b: HPFixed, n: Int) -> HPFixed {
        var prod = SIMD16<UInt64>(repeating: 0)
        for i in 0..<n {
            let ai = a.l[i]
            if ai == 0 { continue }
            var carry: UInt64 = 0
            for j in 0..<n {
                let (hi, lo) = ai.multipliedFullWidth(by: b.l[j])
                let (s1, c1) = lo.addingReportingOverflow(prod[i + j])
                let (s2, c2) = s1.addingReportingOverflow(carry)
                prod[i + j] = s2
                carry = hi &+ (c1 ? 1 : 0) &+ (c2 ? 1 : 0)
            }
            prod[i + n] = carry
        }
        var r = HPFixed()
        for k in 0..<n { r.l[k] = prod[k + n - 1] }
        r.neg = (a.neg != b.neg)
        return r
    }
}

/// Nombre de limbes nécessaire pour un zoom donné (précision du zoom + ~96 bits de marge).
func limbsFor(viewSize: Double) -> Int {
    let bits = -log2(max(viewSize, 1e-300)) + 96
    return min(max(Int(ceil(bits / 64)) + 1, 3), 8)
}

/// Le calcul direct en float32 devient imprécis quand l'espacement entre deux échantillons
/// approche la précision de float32 : on passe alors en mode perturbation.
func needsPerturbation(viewSize: Double, warp: Double, grid: Int, ssaa: Int) -> Bool {
    let spacing = viewSize * (1 - warp) / Double(max(grid - 1, 1)) / Double(max(ssaa, 1))
    return spacing < 5e-6
}

// MARK: - Orbite de référence (haute précision)

struct ReferenceOrbit {
    var floats: [Float] = []     // (re, im) entrelacés, pour le GPU
    var doubles: [Double] = []   // (re, im) entrelacés, pour le CPU
    var offX = 0.0               // position du point de référence par rapport au centre (unités complexes)
    var offY = 0.0
    var hx = HPFixed()           // centre de la vue au moment du calcul
    var hy = HPFixed()
    var count: Int { floats.count / 2 }
}

/// Calcule l'orbite d'un point (centre haute précision) : Z_0 = 0 pour Mandelbrot (c = centre),
/// Z_0 = centre pour Julia (c fixe). S'arrête quand |Z| dépasse le seuil d'échappement.
func buildReference(centerX: HPFixed, centerY: HPFixed, kind: FractalKind,
                    juliaX: Double, juliaY: Double,
                    maxIter: Int, viewSize: Double) -> ReferenceOrbit {
    let n = limbsFor(viewSize: viewSize)
    let cx = centerX.reduced(from: 8, to: n)
    let cy = centerY.reduced(from: 8, to: n)

    var zx: HPFixed, zy: HPFixed, px: HPFixed, py: HPFixed
    if kind == .mandelbrot {
        zx = HPFixed(); zy = HPFixed()
        px = cx; py = cy
    } else {
        zx = cx; zy = cy
        px = HPFixed(juliaX, n: n)
        py = HPFixed(juliaY, n: n)
    }

    var out = ReferenceOrbit()
    out.floats.reserveCapacity(2 * (maxIter + 1))
    out.doubles.reserveCapacity(2 * (maxIter + 1))
    let b2 = 256.0 * 256.0

    for _ in 0...maxIter {
        let xd = zx.toDouble(n: n)
        let yd = zy.toDouble(n: n)
        out.doubles.append(xd)
        out.doubles.append(yd)
        out.floats.append(Float(xd))
        out.floats.append(Float(yd))
        if xd * xd + yd * yd > b2 { break }

        let x2 = HPFixed.mul(zx, zx, n: n)
        let y2 = HPFixed.mul(zy, zy, n: n)
        let xy = HPFixed.mul(zx, zy, n: n)
        let nx = HPFixed.add(HPFixed.sub(x2, y2, n: n), px, n: n)
        let ny = HPFixed.add(HPFixed.add(xy, xy, n: n), py, n: n)
        zx = nx
        zy = ny
    }
    return out
}

/// Choisit la meilleure référence : le centre, ou à défaut un point voisin dont l'orbite dure plus longtemps.
func buildBestReference(centerX: HPFixed, centerY: HPFixed, kind: FractalKind,
                        juliaX: Double, juliaY: Double,
                        maxIter: Int, viewSize: Double, candidates: Int) -> ReferenceOrbit {
    var best = buildReference(centerX: centerX, centerY: centerY, kind: kind,
                              juliaX: juliaX, juliaY: juliaY, maxIter: maxIter, viewSize: viewSize)
    best.hx = centerX
    best.hy = centerY
    if best.count > maxIter || candidates <= 1 { return best }

    let grid: [Double] = candidates >= 25 ? [-0.4, -0.2, 0.0, 0.2, 0.4] : [-0.3, 0.0, 0.3]
    var tried: [(Double, Double)] = []
    for oy in grid {
        for ox in grid where !(ox == 0 && oy == 0) { tried.append((ox, oy)) }
    }
    tried.sort { $0.0 * $0.0 + $0.1 * $0.1 < $1.0 * $1.0 + $1.1 * $1.1 }

    for (ox, oy) in tried {
        let dx = ox * viewSize
        let dy = oy * viewSize
        let cx = HPFixed.add(centerX, HPFixed(dx, n: 8), n: 8)
        let cy = HPFixed.add(centerY, HPFixed(dy, n: 8), n: 8)
        var r = buildReference(centerX: cx, centerY: cy, kind: kind,
                               juliaX: juliaX, juliaY: juliaY, maxIter: maxIter, viewSize: viewSize)
        r.offX = dx
        r.offY = dy
        r.hx = centerX
        r.hy = centerY
        if r.count > best.count { best = r }
        if best.count > maxIter { break }
    }
    return best
}

struct ViewSig: Equatable {
    var hx: HPFixed
    var hy: HPFixed
    var viewSize: Double
    var jx: Double
    var jy: Double
    var kind: Int
    var iters: Int
    var heightMode: Int
    var exponent: Double
    var warp: Double
    var ssaa: Int
}

struct RefKey: Equatable {
    var hx: HPFixed
    var hy: HPFixed
    var jx: Double
    var jy: Double
    var kind: Int
    var iters: Int
    var limbs: Int
    var vs: Double
    var best: Bool
}

// MARK: - Modèle

enum FractalKind: Int, CaseIterable, Identifiable {
    case mandelbrot = 0, julia = 1
    var id: Int { rawValue }
    var label: String { self == .mandelbrot ? "Mandelbrot" : "Julia" }
}

enum HeightMode: Int, CaseIterable, Identifiable {
    case distance = 0, iterations = 1
    var id: Int { rawValue }
    var label: String { self == .distance ? "Distance" : "Itérations" }
}

enum ColorMode: Int, CaseIterable, Identifiable {
    case iterations = 0, altitude = 1
    var id: Int { rawValue }
    var label: String { self == .iterations ? "Itérations" : "Altitude" }
}

enum ViewMode: Int, CaseIterable, Identifiable {
    case orbit = 0, explore = 1
    var id: Int { rawValue }
    var label: String { self == .orbit ? "Orbite" : "Exploration" }
}

enum MouseMode: Int, CaseIterable, Identifiable {
    case move = 0, rotate = 1
    var id: Int { rawValue }
    var label: String { self == .move ? "Déplacer" : "Tourner" }
}

enum ExportFormat: Int, CaseIterable, Identifiable {
    case heic = 0, png = 1, tiff = 2
    var id: Int { rawValue }
    var label: String {
        switch self {
        case .heic: return "HEIC"
        case .png:  return "PNG 16 bits"
        case .tiff: return "TIFF 16 bits"
        }
    }
    var ext: String {
        switch self {
        case .heic: return "heic"
        case .png:  return "png"
        case .tiff: return "tiff"
        }
    }
    var utType: UTType {
        switch self {
        case .heic: return .heic
        case .png:  return .png
        case .tiff: return .tiff
        }
    }
}

struct OutputSize: Identifiable {
    let id: Int
    let name: String
    let w: Int
    let h: Int
}

let outputSizes = [
    OutputSize(id: 0, name: "4K – 3840×2160", w: 3840, h: 2160),
    OutputSize(id: 1, name: "8K – 7680×4320", w: 7680, h: 4320),
    OutputSize(id: 2, name: "12K – 11520×6480", w: 11520, h: 6480),
    OutputSize(id: 3, name: "16K – 15360×8640", w: 15360, h: 8640),
    OutputSize(id: 4, name: "Carré 8K – 8192×8192", w: 8192, h: 8192),
    OutputSize(id: 5, name: "Carré 16K – 16384×16384", w: 16384, h: 16384)
]

final class CancelToken {
    var cancelled = false
}

let paletteNames = ["Terre", "Feu", "Océan", "Arc-en-ciel", "Néon", "Noir & blanc", "Aurore"]

final class FractalModel: ObservableObject {
    // Mode
    @Published var mode: ViewMode = .orbit {
        didSet { if mode == .explore && oldValue != .explore { spawnExplorer() } }
    }
    @Published var mouseMode: MouseMode = .move

    // Fractale
    @Published var kind: FractalKind = .julia
    @Published var centerX = 0.0          // copie en Double du centre haute précision (affichage, calcul standard)
    @Published var centerY = 0.0
    @Published var viewSize = 3.5
    @Published var juliaX = -0.7621
    @Published var juliaY = -0.0801
    @Published var animateJulia = false
    @Published var baseIter = 300.0
    @Published var autoIter = true

    // Centre de la vue en haute précision (source de vérité)
    var hpX = HPFixed(0.0, n: 8)
    var hpY = HPFixed(0.0, n: 8)
    var currentRef: ReferenceOrbit?       // orbite de référence courante (zoom profond), partagée avec le CPU
    @Published var precisionNote = "Précision standard (float32)"

    // Relief et couleurs
    @Published var heightMode: HeightMode = .distance
    @Published var heightScale = 0.6
    @Published var exponent = 0.35
    @Published var palette = 0
    @Published var colorMode: ColorMode = .altitude
    @Published var colorFreq = 0.04
    @Published var colorOffset = 0.0

    // Lumière
    @Published var lightLamp = false      // false = soleil, true = lampe ponctuelle
    @Published var lightAz = 1.03         // azimut (rad)
    @Published var lightEl = 0.94         // élévation (rad)
    @Published var lightDist = 2.0        // distance de la lampe (unités monde)
    @Published var lightIntensity = 1.0
    @Published var sunSize = 0.03         // rayon angulaire du soleil (rad) : disque et douceur des ombres

    // Ciel
    @Published var skyRealistic = true
    @Published var cloudsOn = true
    @Published var cloudCover = 0.5
    @Published var cloudAnimate = true
    var skyTime = 0.0

    // Qualité temps réel
    @Published var gridSize = 1024
    @Published var centerDensity = 0.8    // 0 = grille uniforme, 0.95 = très dense au centre
    @Published var ssaa = 2               // suréchantillonnage fractal (n × n)
    @Published var shadowSteps = 64       // 0 = pas d'ombres
    @Published var aoLevel = 1            // occlusion ambiante : 0, 1, 2
    @Published var adaptive = true        // raffinement progressif
    @Published var wireframe = false

    // Caméra orbite
    @Published var azimuth = -0.35
    @Published var elevation = 0.7
    @Published var distance = 2.2
    @Published var autoRotate = false
    let orbitFov: Double = 45 * Double.pi / 180

    // Exploration
    @Published var yaw = 0.0
    @Published var pitch = -0.15
    @Published var walkSpeed = 0.25       // unités monde / seconde
    @Published var eyeHeight = 0.04
    @Published var exploreFov = 75.0      // degrés
    @Published var nightSky = false       // (ciel simple uniquement)
    @Published var captured = false
    var eyeY = 0.0
    var vy = 0.0
    var grounded = false

    // Rendu offline
    @Published var offSizeIndex = 1       // 8K
    @Published var offGrid = 16384
    @Published var offIter = 10000.0
    @Published var offSsaa = 1
    @Published var offShadow = 256
    @Published var offAO = 2
    @Published var offFormat: ExportFormat = .heic
    @Published var offQuality = 0.95
    @Published var offlineBusy = false
    @Published var offlineProgress = 0.0
    @Published var offlineStatus = ""
    @Published var lastExportURL: URL?
    var cancelToken = CancelToken()
    weak var renderer: Renderer?
    let gpuWorkingSet: Double = Double(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)

    // Entrées clavier
    var keys = Set<UInt16>()
    var shift = false

    var lastViewProj = matrix_identity_float4x4
    var animationAngle = 0.0

    var effectiveIter: Int {
        var it = baseIter
        if autoIter { it += 80.0 * max(0.0, log2(3.5 / viewSize)) }
        return Int(min(it, 10000))
    }

    // MARK: Centre haute précision

    func setCenter(_ x: Double, _ y: Double) {
        hpX = HPFixed(x, n: 8)
        hpY = HPFixed(y, n: 8)
        centerX = x
        centerY = y
    }

    /// Déplace le centre d'un petit écart (exact en haute précision).
    func shiftCenter(dx: Double, dy: Double) {
        hpX = HPFixed.add(hpX, HPFixed(dx, n: 8), n: 8)
        hpY = HPFixed.add(hpY, HPFixed(dy, n: 8), n: 8)
        centerX = hpX.toDouble(n: 8)
        centerY = hpY.toDouble(n: 8)
    }

    func resetView() {
        setCenter((kind == .mandelbrot) ? -0.5 : 0.0, 0.0)
        viewSize = 3.5
        azimuth = -0.35
        elevation = 0.7
        distance = 2.2
        if mode == .explore { spawnExplorer() }
    }

    /// Déplace la lumière à la souris (touche L maintenue)
    func moveLight(dx: Double, dy: Double) {
        let a = lightAz + dx * 0.01
        lightAz = atan2(sin(a), cos(a))
        lightEl = min(max(lightEl - dy * 0.01, -0.35), 1.55)
    }

    // MARK: Rendu offline : lancement / annulation

    func startOffline() {
        guard !offlineBusy else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [offFormat.utType]
        panel.nameFieldStringValue = "fractale3d.\(offFormat.ext)"
        panel.canCreateDirectories = true
        panel.title = "Exporter le rendu offline"
        panel.begin { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            self?.renderer?.beginOffline(url: url)
        }
    }

    func cancelOffline() {
        cancelToken.cancelled = true
        offlineStatus = "Annulation en cours…"
    }

    // MARK: Hauteur du terrain côté CPU (même formule que le kernel, en Double)

    /// Calcul direct (zoom modéré)
    func terrainH(_ px: Double, _ py: Double) -> Double {
        let maxI = effectiveIter
        let mandel = (kind == .mandelbrot)
        var zx = mandel ? 0.0 : px
        var zy = mandel ? 0.0 : py
        let cx = mandel ? px : juliaX
        let cy = mandel ? py : juliaY
        var dx = mandel ? 0.0 : 1.0
        var dy = 0.0
        let bailout = 256.0
        let b2 = bailout * bailout
        var i = 0
        var r2 = 0.0
        while i < maxI {
            r2 = zx * zx + zy * zy
            if r2 > b2 { break }
            let ndx = 2 * (zx * dx - zy * dy) + (mandel ? 1.0 : 0.0)
            let ndy = 2 * (zx * dy + zy * dx)
            dx = ndx
            dy = ndy
            let nzx = zx * zx - zy * zy + cx
            zy = 2 * zx * zy + cy
            zx = nzx
            i += 1
        }
        if i >= maxI { return 0 }
        let r = sqrt(r2)
        let mu = Double(i) + 1 - log2(log(r) / log(bailout))
        var t: Double
        if heightMode == .distance {
            var d = 0.5 * r * log(r) / max(hypot(dx, dy), 1e-300)
            if !d.isFinite { d = 0 }
            t = min(max(d / viewSize * 4, 0), 1)
        } else {
            t = 1 - min(max(log(1 + max(mu, 0)) / log(1 + Double(maxI)), 0), 1)
        }
        return -pow(t, exponent)
    }

    /// Calcul par perturbation (zoom profond). (offX, offY) : écart au centre utilisé pour construire `ref`.
    func terrainHDeep(offX: Double, offY: Double, ref: ReferenceOrbit) -> Double {
        let maxI = effectiveIter
        let mandel = (kind == .mandelbrot)
        let cnt = ref.count
        if cnt == 0 { return 0 }
        let ox = offX - ref.offX
        let oy = offY - ref.offY
        let r0x = ref.doubles[0], r0y = ref.doubles[1]
        var dx = mandel ? 0.0 : ox
        var dy = mandel ? 0.0 : oy
        let dcx = mandel ? ox : 0.0
        let dcy = mandel ? oy : 0.0
        var wx = mandel ? 0.0 : 1.0       // dérivée (mise à l'échelle)
        var wy = 0.0
        var oneX = mandel ? 1.0 : 0.0
        var dzLog = 0.0
        var m = 0
        let last = cnt - 1
        let b2 = 256.0 * 256.0
        var i = 0
        var r2 = 0.0
        while i < maxI {
            let zx0 = ref.doubles[2 * m]
            let zy0 = ref.doubles[2 * m + 1]
            let fx = zx0 + dx
            let fy = zy0 + dy
            r2 = fx * fx + fy * fy
            if r2 > b2 { break }
            var Zx = zx0, Zy = zy0
            if r2 < dx * dx + dy * dy || m >= last {
                dx = fx - r0x
                dy = fy - r0y
                m = 0
                Zx = r0x
                Zy = r0y
            }
            let ndx = 2 * (fx * wx - fy * wy) + oneX
            let ndy = 2 * (fx * wy + fy * wx)
            wx = ndx
            wy = ndy
            if max(abs(wx), abs(wy)) > 1e100 {
                wx *= 1e-100
                wy *= 1e-100
                oneX *= 1e-100
                dzLog += 230.2585093
            }
            let nx = 2 * (Zx * dx - Zy * dy) + (dx * dx - dy * dy) + dcx
            let ny = 2 * (Zx * dy + Zy * dx) + 2 * dx * dy + dcy
            dx = nx
            dy = ny
            m += 1
            i += 1
        }
        if i >= maxI { return 0 }
        let r = sqrt(r2)
        let mu = Double(i) + 1 - log2(log(r) / log(256.0))
        var t: Double
        if heightMode == .distance {
            let lg = log(0.5 * r * log(r)) - log(max(hypot(wx, wy), 1e-300)) - dzLog
                     - log(viewSize) + log(4.0)
            let tt = exp(lg)
            t = tt.isNaN ? 0 : min(max(tt, 0), 1)
        } else {
            t = 1 - min(max(log(1 + max(mu, 0)) / log(1 + Double(maxI)), 0), 1)
        }
        return -pow(t, exponent)
    }

    /// Altitude du sol (unités monde) sous le personnage : maximum sur 5 points proches,
    /// pour rester au-dessus du maillage interpolé.
    func groundY() -> Double {
        let d = 0.002 * viewSize / 2
        let offsets: [(Double, Double)] = [(0, 0), (d, 0), (-d, 0), (0, d), (0, -d)]
        var m = -Double.infinity

        let deep = needsPerturbation(viewSize: viewSize, warp: centerDensity, grid: gridSize, ssaa: ssaa)
        if deep, let r = currentRef {
            // Écart entre le centre actuel et celui pour lequel la référence a été calculée
            let sx = HPFixed.sub(hpX, r.hx, n: 8).toDouble(n: 8)
            let sy = HPFixed.sub(hpY, r.hy, n: 8).toDouble(n: 8)
            for o in offsets {
                m = max(m, terrainHDeep(offX: o.0 + sx, offY: o.1 + sy, ref: r) * heightScale)
            }
        } else {
            for o in offsets {
                m = max(m, terrainH(centerX + o.0, centerY + o.1) * heightScale)
            }
        }
        return m
    }

    func spawnExplorer() {
        yaw = -azimuth
        pitch = -0.15
        keys.removeAll()
        vy = 0
        eyeY = groundY() + eyeHeight
        grounded = true
    }

    // MARK: Mise à jour à chaque image

    func step(_ dt: Double) {
        func down(_ k: UInt16) -> Bool { keys.contains(k) }

        if mode == .orbit {
            var changed = false
            if autoRotate { azimuth += dt * 0.25; changed = true }
            if down(123) { azimuth -= 1.5 * dt; changed = true }
            if down(124) { azimuth += 1.5 * dt; changed = true }
            if changed { azimuth = atan2(sin(azimuth), cos(azimuth)) }
            if down(126) { elevation = min(elevation + 1.0 * dt, 1.55) }
            if down(125) { elevation = max(elevation - 1.0 * dt, 0.05) }
            if down(13) { distance = max(distance * exp(-1.2 * dt), 0.25) }
            if down(1)  { distance = min(distance * exp(1.2 * dt), 8.0) }
            return
        }

        // --- Exploration ---
        if down(123) && !down(124) { yaw -= 1.8 * dt }
        if down(124) && !down(123) { yaw += 1.8 * dt }

        var fw = 0.0, st = 0.0
        if down(13) || down(126) { fw += 1 }    // W / Z / flèche haut
        if down(1)  || down(125) { fw -= 1 }    // S / flèche bas
        if down(2) { st += 1 }                  // D
        if down(0) { st -= 1 }                  // A / Q
        let len = hypot(fw, st)
        if len > 0 {
            fw /= len
            st /= len
            let speed = walkSpeed * (shift ? 3.0 : 1.0)
            let sy = sin(yaw), cy = cos(yaw)
            let dxw = (sy * fw + cy * st) * speed * dt
            let dzw = (-cy * fw + sy * st) * speed * dt
            shiftCenter(dx: dxw * viewSize / 2, dy: -dzw * viewSize / 2)
        }

        // Verticalité : gravité, saut, suivi du relief
        let gravity = 3.0, jumpSpeed = 0.9
        if down(49) && grounded { vy = jumpSpeed }
        let target = groundY() + eyeHeight
        vy -= gravity * dt
        eyeY += vy * dt
        if eyeY <= target {
            eyeY += (target - eyeY) * min(1.0, dt * 30)
            if vy < 0 { vy = 0 }
            grounded = true
        } else {
            grounded = false
        }
    }
}

// MARK: - Matrices

func perspective(fovy: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
    let ys = 1 / tan(fovy / 2)
    let xs = ys / aspect
    let zs = far / (near - far)
    return simd_float4x4(columns: (
        SIMD4<Float>(xs, 0, 0, 0),
        SIMD4<Float>(0, ys, 0, 0),
        SIMD4<Float>(0, 0, zs, -1),
        SIMD4<Float>(0, 0, zs * near, 0)))
}

func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
    let f = simd_normalize(center - eye)
    let s = simd_normalize(simd_cross(f, up))
    let u = simd_cross(s, f)
    return simd_float4x4(columns: (
        SIMD4<Float>(s.x, u.x, -f.x, 0),
        SIMD4<Float>(s.y, u.y, -f.y, 0),
        SIMD4<Float>(s.z, u.z, -f.z, 0),
        SIMD4<Float>(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)))
}

/// Même déformation de grille que le shader (côté CPU, pour le découpage en blocs)
func warpCPU(_ s: Float, _ a: Float) -> Float {
    return (1 - a) * s + a * s * abs(s)
}

func fmtDuration(_ seconds: Double) -> String {
    let t = Int(max(seconds, 0).rounded())
    if t >= 3600 { return "\(t / 3600) h \((t % 3600) / 60) min" }
    if t >= 60 { return "\(t / 60) min \(t % 60) s" }
    return "\(t) s"
}

// MARK: - Moteur de rendu Metal

struct CameraSetup {
    var eye: SIMD3<Float>
    var viewProj: simd_float4x4
    var fogStart: Float
    var fogEnd: Float
    var sky: SIMD3<Float>
}

final class Renderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let library: MTLLibrary
    private let computePSO: MTLComputePipelineState
    private let renderPSO: MTLRenderPipelineState
    private let skyPSO: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let skyDepthState: MTLDepthStencilState
    private let dummyRef: MTLBuffer
    private let model: FractalModel

    // Une texture et un index buffer par résolution utilisée (pleine + basse)
    private var textures: [Int: MTLTexture] = [:]
    private var computed: [Int: ComputeParams] = [:]
    private var indexBuffers: [Int: MTLBuffer] = [:]

    // Zoom profond : orbite de référence courante
    private var refBuffer: MTLBuffer?
    private var refCur: ReferenceOrbit?
    private var refKey: RefKey?
    private var refSerial: Int32 = 0

    private var lastSig: ViewSig?
    private var lastChange = CACurrentMediaTime()
    private var lastTime = CACurrentMediaTime()
    var onFrame: (() -> Void)?

    init?(view: MTKView, model: FractalModel) {
        guard let device = view.device, let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
        self.model = model
        do {
            let lib = try device.makeLibrary(source: metalSource, options: nil)
            library = lib
            guard let cf = lib.makeFunction(name: "fractalHeight"),
                  let vf = lib.makeFunction(name: "meshVertex"),
                  let ff = lib.makeFunction(name: "meshFragment"),
                  let sv = lib.makeFunction(name: "skyVertex"),
                  let sf = lib.makeFunction(name: "skyFragment") else { return nil }
            computePSO = try device.makeComputePipelineState(function: cf)

            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = vf
            d.fragmentFunction = ff
            d.rasterSampleCount = view.sampleCount
            d.colorAttachments[0].pixelFormat = view.colorPixelFormat
            d.depthAttachmentPixelFormat = view.depthStencilPixelFormat
            renderPSO = try device.makeRenderPipelineState(descriptor: d)

            let sd = MTLRenderPipelineDescriptor()
            sd.vertexFunction = sv
            sd.fragmentFunction = sf
            sd.rasterSampleCount = view.sampleCount
            sd.colorAttachments[0].pixelFormat = view.colorPixelFormat
            sd.depthAttachmentPixelFormat = view.depthStencilPixelFormat
            skyPSO = try device.makeRenderPipelineState(descriptor: sd)
        } catch {
            print("Erreur Metal :", error)
            return nil
        }
        let dd = MTLDepthStencilDescriptor()
        dd.depthCompareFunction = .less
        dd.isDepthWriteEnabled = true
        guard let ds = device.makeDepthStencilState(descriptor: dd) else { return nil }
        depthState = ds

        // Le ciel est dessiné après le relief, à la profondeur maximale, sans écrire la profondeur
        let sdd = MTLDepthStencilDescriptor()
        sdd.depthCompareFunction = .lessEqual
        sdd.isDepthWriteEnabled = false
        guard let sds = device.makeDepthStencilState(descriptor: sdd) else { return nil }
        skyDepthState = sds

        guard let dr = device.makeBuffer(length: 16, options: .storageModeShared) else { return nil }
        dummyRef = dr
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    // MARK: Caméra et lumière (partagées entre le rendu direct et le rendu offline)

    func cameraSetup(aspect: Float) -> CameraSetup {
        let explore = (model.mode == .explore)
        let night = SIMD3<Float>(0.03, 0.03, 0.06)
        let day = SIMD3<Float>(0.55, 0.70, 0.90)
        let sky = (explore && !model.nightSky) ? day : night

        let eye: SIMD3<Float>
        let proj: simd_float4x4
        let vm: simd_float4x4
        var fogStart: Float = 0
        var fogEnd: Float = 0

        if explore {
            let yaw = Float(model.yaw), pitch = Float(model.pitch)
            let dir = SIMD3<Float>(sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch))
            eye = SIMD3<Float>(0, Float(model.eyeY), 0)
            proj = perspective(fovy: Float(model.exploreFov) * .pi / 180,
                               aspect: aspect, near: 0.003, far: 20)
            vm = lookAt(eye: eye, center: eye + dir, up: SIMD3<Float>(0, 1, 0))
            fogStart = 0.35
            fogEnd = 0.95
        } else {
            let az = Float(model.azimuth), el = Float(model.elevation)
            eye = SIMD3<Float>(cos(el) * sin(az), sin(el), cos(el) * cos(az)) * Float(model.distance)
            proj = perspective(fovy: Float(model.orbitFov), aspect: aspect, near: 0.02, far: 50)
            vm = lookAt(eye: eye, center: SIMD3<Float>(0, 0, 0), up: SIMD3<Float>(0, 1, 0))
        }
        return CameraSetup(eye: eye, viewProj: proj * vm,
                           fogStart: fogStart, fogEnd: fogEnd, sky: sky)
    }

    /// Paramètres de rendu communs (caméra, lumière, ciel, couleurs)
    func makeRenderParams(cam: CameraSetup, n: Int, iters: Int,
                          shadowSteps: Int, aoLevel: Int) -> RenderParams {
        let lamp = model.lightLamp
        let az = Float(model.lightAz)
        let el = Float(lamp ? max(model.lightEl, 0.03) : model.lightEl)
        let dir = SIMD3<Float>(cos(el) * sin(az), sin(el), cos(el) * cos(az))
        let inten = Float(model.lightIntensity)
        let radius = Float(model.sunSize)
        let clouds: Float = (model.skyRealistic && model.cloudsOn) ? 1 : 0

        return RenderParams(viewProj: cam.viewProj,
                            invViewProj: cam.viewProj.inverse,
                            eye: SIMD4<Float>(cam.eye, 1),
                            fogColor: SIMD4<Float>(cam.sky, 1),
                            lightDir: SIMD4<Float>(dir, Float(model.lightDist)),
                            lightColor: SIMD4<Float>(inten, inten, inten, lamp ? 1 : 0),
                            skyA: SIMD4<Float>(model.skyRealistic ? 1 : 0, clouds,
                                               Float(model.cloudCover), Float(model.skyTime)),
                            skyB: SIMD4<Float>(radius, tan(radius), 0, 0),
                            heightScale: Float(model.heightScale),
                            gridSize: Int32(n),
                            palette: Int32(model.palette),
                            colorMode: Int32(model.colorMode.rawValue),
                            colorFreq: Float(model.colorFreq),
                            colorOffset: Float(model.colorOffset),
                            fogStart: cam.fogStart,
                            fogEnd: cam.fogEnd,
                            warpA: Float(model.centerDensity),
                            shadowSteps: Int32(shadowSteps),
                            maxIterF: Float(iters),
                            aoLevel: Int32(aoLevel))
    }

    // MARK: Ressources par résolution

    private func texture(for n: Int, keep: Set<Int>) -> MTLTexture? {
        for k in Array(textures.keys) where !keep.contains(k) {
            textures[k] = nil
            computed[k] = nil
        }
        if let t = textures[n] { return t }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float,
                                                          width: n, height: n, mipmapped: false)
        td.usage = [.shaderRead, .shaderWrite]
        td.storageMode = .private
        guard let t = device.makeTexture(descriptor: td) else { return nil }
        textures[n] = t
        return t
    }

    private func indexBuffer(for n: Int, keep: Set<Int>) -> MTLBuffer? {
        for k in Array(indexBuffers.keys) where !keep.contains(k) { indexBuffers[k] = nil }
        if let b = indexBuffers[n] { return b }
        let count = 6 * (n - 1) * (n - 1)
        guard let buf = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride,
                                          options: .storageModeShared) else { return nil }
        let p = buf.contents().bindMemory(to: UInt32.self, capacity: count)
        let nn = UInt32(n)
        var k = 0
        for y in 0..<(n - 1) {
            var i0 = UInt32(y) * nn
            for _ in 0..<(n - 1) {
                let i1 = i0 + 1
                let i2 = i0 + nn
                let i3 = i2 + 1
                p[k] = i0; p[k + 1] = i1; p[k + 2] = i2
                p[k + 3] = i1; p[k + 4] = i3; p[k + 5] = i2
                k += 6
                i0 += 1
            }
        }
        indexBuffers[n] = buf
        return buf
    }

    private func notePrecision(_ text: String) {
        if model.precisionNote != text { model.precisionNote = text }
    }

    // MARK: Image (temps réel)

    func draw(in view: MTKView) {
        // Pendant un rendu offline, la vue directe est figée (le GPU est réservé au rendu)
        if model.offlineBusy { return }

        let now = CACurrentMediaTime()
        let dt = min(now - lastTime, 0.1)
        lastTime = now

        // Entrées / physique / animations
        model.step(dt)
        if model.animateJulia {
            model.animationAngle += dt * 0.25
            model.juliaX = 0.7885 * cos(model.animationAngle)
            model.juliaY = 0.7885 * sin(model.animationAngle)
        }
        if model.skyRealistic && model.cloudsOn && model.cloudAnimate {
            model.skyTime += dt
        }
        onFrame?()

        let aspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
        let cam = cameraSetup(aspect: aspect)
        view.clearColor = MTLClearColor(red: Double(cam.sky.x), green: Double(cam.sky.y),
                                        blue: Double(cam.sky.z), alpha: 1)

        // 1) Raffinement progressif : basse résolution pendant les mouvements
        let fullN = model.gridSize
        let lowN = min(fullN, 768)
        let iters = model.effectiveIter
        let sig = ViewSig(hx: model.hpX, hy: model.hpY, viewSize: model.viewSize,
                          jx: model.juliaX, jy: model.juliaY, kind: model.kind.rawValue,
                          iters: iters, heightMode: model.heightMode.rawValue,
                          exponent: model.exponent, warp: model.centerDensity, ssaa: model.ssaa)
        if sig != lastSig {
            lastSig = sig
            lastChange = now
        }
        let settled = (now - lastChange) >= 0.25
        let moving = model.adaptive && !settled
        let n = moving ? lowN : fullN
        let ssaaEff = moving ? 1 : model.ssaa

        // 2) Zoom profond : orbite de référence haute précision
        let deep = needsPerturbation(viewSize: model.viewSize, warp: model.centerDensity,
                                     grid: fullN, ssaa: model.ssaa)
        var refLen: Int32 = 1
        var refOffX: Float = 0
        var refOffY: Float = 0
        if deep {
            let key = RefKey(hx: model.hpX, hy: model.hpY, jx: model.juliaX, jy: model.juliaY,
                             kind: model.kind.rawValue, iters: iters,
                             limbs: limbsFor(viewSize: model.viewSize),
                             vs: settled ? model.viewSize : 0, best: settled)
            if key != refKey || refBuffer == nil || refCur == nil {
                let r = buildBestReference(centerX: model.hpX, centerY: model.hpY,
                                           kind: model.kind,
                                           juliaX: model.juliaX, juliaY: model.juliaY,
                                           maxIter: iters, viewSize: model.viewSize,
                                           candidates: settled ? 9 : 1)
                refBuffer = device.makeBuffer(bytes: r.floats,
                                              length: r.floats.count * MemoryLayout<Float>.stride,
                                              options: .storageModeShared)
                refCur = r
                refKey = key
                refSerial &+= 1
                model.currentRef = r
                let bits = (limbsFor(viewSize: model.viewSize) - 1) * 64
                notePrecision("Haute précision (perturbation) · \(bits) bits · orbite de \(r.count) pts")
            }
            if let r = refCur {
                refLen = Int32(r.count)
                refOffX = Float(r.offX)
                refOffY = Float(r.offY)
            }
        } else {
            if model.currentRef != nil { model.currentRef = nil }
            refCur = nil
            refBuffer = nil
            refKey = nil
            notePrecision("Précision standard (float32)")
        }

        guard let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer() else { return }

        var cp = ComputeParams(centerX: Float(model.centerX),
                               centerY: Float(model.centerY),
                               juliaX: Float(model.juliaX),
                               juliaY: Float(model.juliaY),
                               viewSize: Float(model.viewSize),
                               maxIter: Int32(iters),
                               bailout: 256,
                               mode: Int32(model.kind.rawValue),
                               heightMode: Int32(model.heightMode.rawValue),
                               exponent: Float(model.exponent),
                               gridSize: Int32(n),
                               warpA: Float(model.centerDensity),
                               ssaa: Int32(ssaaEff),
                               cycle: 1,
                               originX: 0,
                               originY: 0,
                               perturb: deep ? 1 : 0,
                               refLen: refLen,
                               logViewSize: Float(log(model.viewSize)),
                               refOffX: refOffX,
                               refOffY: refOffY,
                               refSerial: refSerial)

        let keep: Set<Int> = [fullN, lowN]
        guard let tex = texture(for: n, keep: keep),
              let ib = indexBuffer(for: n, keep: keep) else { return }

        if computed[n] != cp {
            if let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(computePSO)
                enc.setBytes(&cp, length: MemoryLayout<ComputeParams>.stride, index: 0)
                enc.setBuffer(refBuffer ?? dummyRef, offset: 0, index: 1)
                enc.setTexture(tex, index: 0)
                enc.dispatchThreads(MTLSize(width: n, height: n, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
            }
            computed[n] = cp
        }

        // 3) Caméra, lumière et ciel
        model.lastViewProj = cam.viewProj
        var rp = makeRenderParams(cam: cam, n: n, iters: iters,
                                  shadowSteps: model.shadowSteps, aoLevel: model.aoLevel)

        // 4) Rendu du relief puis du ciel
        if let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(renderPSO)
            enc.setDepthStencilState(depthState)
            enc.setTriangleFillMode(model.wireframe ? .lines : .fill)
            enc.setCullMode(.none)
            enc.setVertexBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
            enc.setVertexTexture(tex, index: 0)
            enc.setFragmentBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
            enc.setFragmentTexture(tex, index: 0)
            enc.drawIndexedPrimitives(type: .triangle,
                                      indexCount: 6 * (n - 1) * (n - 1),
                                      indexType: .uint32,
                                      indexBuffer: ib,
                                      indexBufferOffset: 0)

            if model.skyRealistic {
                enc.setTriangleFillMode(.fill)
                enc.setRenderPipelineState(skyPSO)
                enc.setDepthStencilState(skyDepthState)
                enc.setFragmentBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            enc.endEncoding()
        }
        cmd.present(drawable)
        cmd.commit()
    }
}

// MARK: - Rendu offline

struct OfflineJob {
    var compute: ComputeParams
    var render: RenderParams
    var sky: SIMD3<Float>
    var width: Int
    var height: Int
    var grid: Int
    var heightScale: Float
    var format: ExportFormat
    var quality: Double
    var url: URL
    var cancel: CancelToken
    var startTime: Double
    // Zoom profond
    var hpX: HPFixed
    var hpY: HPFixed
    var viewSizeD: Double
    var kind: FractalKind
    var juliaX: Double
    var juliaY: Double
}

enum OfflineOutcome {
    case done(URL, String)
    case cancelled
    case failed(String)
}

struct ChunkBox {
    var ox = 0
    var oy = 0
    var minX: Float = 0
    var maxX: Float = 0
    var minY: Float = 0
    var maxY: Float = 0
    var always = false
}

// --- Export d'image ---

func makeImage16(_ buf: UnsafeMutableRawPointer, _ w: Int, _ h: Int) -> CGImage? {
    guard let provider = CGDataProvider(dataInfo: nil, data: buf, size: w * h * 8,
                                        releaseData: { _, _, _ in }) else { return nil }
    let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue
                            | CGBitmapInfo.byteOrder16Little.rawValue)
    return CGImage(width: w, height: h, bitsPerComponent: 16, bitsPerPixel: 64,
                   bytesPerRow: w * 8, space: cs, bitmapInfo: info, provider: provider,
                   decode: nil, shouldInterpolate: false, intent: .defaultIntent)
}

func makeImage8(_ buf: UnsafeMutablePointer<UInt8>, _ w: Int, _ h: Int) -> CGImage? {
    guard let provider = CGDataProvider(dataInfo: nil, data: buf, size: w * h * 4,
                                        releaseData: { _, _, _ in }) else { return nil }
    let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
    return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
                   bytesPerRow: w * 4, space: cs, bitmapInfo: info, provider: provider,
                   decode: nil, shouldInterpolate: false, intent: .defaultIntent)
}

func writeImage(_ img: CGImage, to url: URL, type: UTType, quality: Double?) -> Bool {
    try? FileManager.default.removeItem(at: url)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
    else { return false }
    var props: [CFString: Any] = [:]
    if let q = quality { props[kCGImageDestinationLossyCompressionQuality] = q }
    CGImageDestinationAddImage(dest, img, props as CFDictionary)
    return CGImageDestinationFinalize(dest)
}

/// Écrit l'image (16 bits par canal, RGBA little-endian) dans le format demandé.
/// Retourne le fichier effectivement écrit et une note (repli éventuel).
func exportImage(buffer: UnsafeMutableRawPointer, width w: Int, height h: Int,
                 format: ExportFormat, quality: Double, url: URL) -> (URL, String)? {
    guard let img16 = makeImage16(buffer, w, h) else { return nil }

    switch format {
    case .png:
        return writeImage(img16, to: url, type: .png, quality: nil) ? (url, "PNG 16 bits") : nil
    case .tiff:
        return writeImage(img16, to: url, type: .tiff, quality: nil) ? (url, "TIFF 16 bits") : nil
    case .heic:
        if writeImage(img16, to: url, type: .heic, quality: quality) {
            return (url, "HEIC")
        }
        // Repli 1 : HEIC 8 bits
        let count = w * h * 4
        let b8 = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
        defer { b8.deallocate() }
        let src = buffer.bindMemory(to: UInt16.self, capacity: count)
        DispatchQueue.concurrentPerform(iterations: h) { y in
            let o = y * w * 4
            for i in 0..<(w * 4) {
                b8[o + i] = UInt8((UInt32(src[o + i]) * 255 + 32767) / 65535)
            }
        }
        if let img8 = makeImage8(b8, w, h),
           writeImage(img8, to: url, type: .heic, quality: quality) {
            return (url, "HEIC 8 bits")
        }
        // Repli 2 : PNG 16 bits à côté
        let png = url.deletingPathExtension().appendingPathExtension("png")
        if writeImage(img16, to: png, type: .png, quality: nil) {
            return (png, "HEIC impossible à cette taille : PNG 16 bits enregistré à la place")
        }
        return nil
    }
}

extension Renderer {

    /// Lance le rendu offline avec l'état actuel de la vue (appelé sur le thread principal).
    func beginOffline(url: URL) {
        guard !model.offlineBusy else { return }

        let size = outputSizes[min(max(model.offSizeIndex, 0), outputSizes.count - 1)]
        let aspect = Float(size.w) / Float(size.h)
        let cam = cameraSetup(aspect: aspect)
        let n = model.offGrid
        let iters = Int(model.offIter)
        let deep = needsPerturbation(viewSize: model.viewSize, warp: model.centerDensity,
                                     grid: n, ssaa: model.offSsaa)

        let comp = ComputeParams(centerX: Float(model.centerX),
                                 centerY: Float(model.centerY),
                                 juliaX: Float(model.juliaX),
                                 juliaY: Float(model.juliaY),
                                 viewSize: Float(model.viewSize),
                                 maxIter: Int32(iters),
                                 bailout: 256,
                                 mode: Int32(model.kind.rawValue),
                                 heightMode: Int32(model.heightMode.rawValue),
                                 exponent: Float(model.exponent),
                                 gridSize: Int32(n),
                                 warpA: Float(model.centerDensity),
                                 ssaa: Int32(model.offSsaa),
                                 cycle: 1,
                                 originX: 0,
                                 originY: 0,
                                 perturb: deep ? 1 : 0,
                                 refLen: 1,
                                 logViewSize: Float(log(model.viewSize)),
                                 refOffX: 0,
                                 refOffY: 0,
                                 refSerial: 0)

        let rend = makeRenderParams(cam: cam, n: n, iters: iters,
                                    shadowSteps: model.offShadow, aoLevel: model.offAO)

        let token = CancelToken()
        model.cancelToken = token
        model.offlineBusy = true
        model.offlineProgress = 0
        model.offlineStatus = "Préparation…"
        model.lastExportURL = nil

        let job = OfflineJob(compute: comp, render: rend, sky: cam.sky,
                             width: size.w, height: size.h, grid: n,
                             heightScale: Float(model.heightScale),
                             format: model.offFormat, quality: model.offQuality,
                             url: url, cancel: token, startTime: CACurrentMediaTime(),
                             hpX: model.hpX, hpY: model.hpY, viewSizeD: model.viewSize,
                             kind: model.kind, juliaX: model.juliaX, juliaY: model.juliaY)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            let outcome = self.runOffline(job)
            let elapsed = fmtDuration(CACurrentMediaTime() - job.startTime)
            DispatchQueue.main.async {
                self.model.offlineBusy = false
                switch outcome {
                case .done(let file, let note):
                    self.model.offlineProgress = 1
                    self.model.lastExportURL = file
                    self.model.offlineStatus = "Terminé en \(elapsed) · \(file.lastPathComponent) · \(note)"
                case .cancelled:
                    self.model.offlineStatus = "Rendu annulé."
                case .failed(let message):
                    self.model.offlineStatus = "Échec : \(message)"
                }
            }
        }
    }

    private func makeChunkIndexBuffer(cells c: Int) -> MTLBuffer? {
        let count = 6 * c * c
        guard let buf = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride,
                                          options: .storageModeShared) else { return nil }
        let p = buf.contents().bindMemory(to: UInt32.self, capacity: count)
        let row = UInt32(c + 1)
        var k = 0
        for y in 0..<c {
            var i0 = UInt32(y) * row
            for _ in 0..<c {
                let i1 = i0 + 1
                let i2 = i0 + row
                let i3 = i2 + 1
                p[k] = i0; p[k + 1] = i1; p[k + 2] = i2
                p[k + 3] = i1; p[k + 4] = i3; p[k + 5] = i2
                k += 6
                i0 += 1
            }
        }
        return buf
    }

    /// Exécuté sur un thread d'arrière-plan.
    fileprivate func runOffline(_ job: OfflineJob) -> OfflineOutcome {
        let n = job.grid
        let W = job.width
        let H = job.height

        var lastPost = 0.0
        func report(_ progress: Double, _ text: String, force: Bool = false) {
            let now = CACurrentMediaTime()
            if !force && now - lastPost < 0.15 { return }
            lastPost = now
            DispatchQueue.main.async {
                self.model.offlineProgress = progress
                self.model.offlineStatus = text
            }
        }

        // ---------- Étape 0 : orbite de référence (zoom profond) ----------
        var comp = job.compute
        var refBuf: MTLBuffer? = nil
        if comp.perturb != 0 {
            report(0, "Calcul de l'orbite de référence en haute précision…", force: true)
            let r = buildBestReference(centerX: job.hpX, centerY: job.hpY, kind: job.kind,
                                       juliaX: job.juliaX, juliaY: job.juliaY,
                                       maxIter: Int(comp.maxIter), viewSize: job.viewSizeD,
                                       candidates: 25)
            comp.refLen = Int32(r.count)
            comp.refOffX = Float(r.offX)
            comp.refOffY = Float(r.offY)
            refBuf = device.makeBuffer(bytes: r.floats,
                                       length: r.floats.count * MemoryLayout<Float>.stride,
                                       options: .storageModeShared)
            if refBuf == nil { return .failed("Mémoire insuffisante pour l'orbite de référence.") }
        }
        if job.cancel.cancelled { return .cancelled }

        // ---------- Étape 1 : relief (par tuiles) ----------
        report(0, "Allocation du relief \(n)²…", force: true)
        let hd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float,
                                                          width: n, height: n, mipmapped: false)
        hd.usage = [.shaderRead, .shaderWrite]
        hd.storageMode = .private
        guard let hf = device.makeTexture(descriptor: hd) else {
            return .failed("Mémoire GPU insuffisante pour une grille de \(n)². Choisis une grille plus petite.")
        }

        let ssaa = Int(comp.ssaa)
        let work = Int(comp.maxIter) * ssaa * ssaa
        let tile = work <= 16000 ? 512 : (work <= 40000 ? 256 : 128)   // évite le watchdog GPU
        let tiles = (n + tile - 1) / tile
        let totalTiles = tiles * tiles
        var done = 0
        let t1 = CACurrentMediaTime()

        for ty in 0..<tiles {
            for tx in 0..<tiles {
                if job.cancel.cancelled { return .cancelled }
                let err: String? = autoreleasepool { () -> String? in
                    guard let cmd = queue.makeCommandBuffer(),
                          let enc = cmd.makeComputeCommandEncoder() else {
                        return "Impossible de créer la commande GPU."
                    }
                    var cp = comp
                    cp.originX = Int32(tx * tile)
                    cp.originY = Int32(ty * tile)
                    let tw = min(tile, n - tx * tile)
                    let th = min(tile, n - ty * tile)
                    enc.setComputePipelineState(computePSO)
                    enc.setBytes(&cp, length: MemoryLayout<ComputeParams>.stride, index: 0)
                    enc.setBuffer(refBuf ?? dummyRef, offset: 0, index: 1)
                    enc.setTexture(hf, index: 0)
                    enc.dispatchThreads(MTLSize(width: tw, height: th, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    if cmd.status == .error {
                        return "Erreur GPU pendant le calcul du relief : \(cmd.error?.localizedDescription ?? "inconnue")"
                    }
                    return nil
                }
                if let e = err { return .failed(e) }
                done += 1
                let f = Double(done) / Double(totalTiles)
                let elapsed = CACurrentMediaTime() - t1
                let eta = f > 0.01 ? elapsed * (1 - f) / f : 0
                report(0.55 * f,
                       "Étape 1/3 · Calcul du relief \(n)² · \(Int(f * 100)) % · reste ≈ \(fmtDuration(eta))")
            }
        }

        // ---------- Étape 2 : rendu de l'image par tuiles ----------
        report(0.55, "Étape 2/3 · Préparation du rendu \(W)×\(H)…", force: true)

        let chunkCells = 512
        guard let indexBuf = makeChunkIndexBuffer(cells: chunkCells) else {
            return .failed("Mémoire insuffisante (index du maillage).")
        }

        let pso: MTLRenderPipelineState
        let skyPso: MTLRenderPipelineState
        do {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: "meshVertexChunk")
            d.fragmentFunction = library.makeFunction(name: "meshFragment")
            d.rasterSampleCount = 4
            d.colorAttachments[0].pixelFormat = .rgba16Unorm
            d.depthAttachmentPixelFormat = .depth32Float
            pso = try device.makeRenderPipelineState(descriptor: d)

            let sd = MTLRenderPipelineDescriptor()
            sd.vertexFunction = library.makeFunction(name: "skyVertex")
            sd.fragmentFunction = library.makeFunction(name: "skyFragment")
            sd.rasterSampleCount = 4
            sd.colorAttachments[0].pixelFormat = .rgba16Unorm
            sd.depthAttachmentPixelFormat = .depth32Float
            skyPso = try device.makeRenderPipelineState(descriptor: sd)
        } catch {
            return .failed("Pipeline de rendu offline : \(error.localizedDescription)")
        }
        let skyOn = job.render.skyA.x > 0.5

        // Boîtes englobantes écran de chaque bloc du maillage (pour ne dessiner que le nécessaire)
        let nc = (n - 1 + chunkCells - 1) / chunkCells
        let ds = 2 / Float(n - 1)
        let a = job.render.warpA
        let hs = job.heightScale
        var boxes: [ChunkBox] = []
        boxes.reserveCapacity(nc * nc)
        for cy in 0..<nc {
            for cx in 0..<nc {
                var b = ChunkBox()
                b.ox = cx * chunkCells
                b.oy = cy * chunkCells
                let gx1 = min(b.ox + chunkCells, n - 1)
                let gy1 = min(b.oy + chunkCells, n - 1)
                let xs: [Float] = [warpCPU(Float(b.ox) * ds - 1, a), warpCPU(Float(gx1) * ds - 1, a)]
                let zs: [Float] = [-warpCPU(Float(gy1) * ds - 1, a), -warpCPU(Float(b.oy) * ds - 1, a)]
                let ys: [Float] = [min(-hs, 0), max(-hs, 0)]
                var minX = Float.greatestFiniteMagnitude
                var maxX = -Float.greatestFiniteMagnitude
                var minY = Float.greatestFiniteMagnitude
                var maxY = -Float.greatestFiniteMagnitude
                for x in xs {
                    for y in ys {
                        for z in zs {
                            let c = job.render.viewProj * SIMD4<Float>(x, y, z, 1)
                            if c.w < 1e-4 {
                                b.always = true
                            } else {
                                let nx = c.x / c.w, ny = c.y / c.w
                                minX = min(minX, nx); maxX = max(maxX, nx)
                                minY = min(minY, ny); maxY = max(maxY, ny)
                            }
                        }
                    }
                }
                b.minX = minX; b.maxX = maxX; b.minY = minY; b.maxY = maxY
                boxes.append(b)
            }
        }

        guard let out = malloc(W * H * 8) else {
            return .failed("Mémoire insuffisante pour l'image \(W)×\(H).")
        }
        defer { free(out) }

        let tileSize = 1024
        let tilesX = (W + tileSize - 1) / tileSize
        let tilesY = (H + tileSize - 1) / tileSize
        let totalRender = tilesX * tilesY
        var renderDone = 0
        let t2 = CACurrentMediaTime()

        for tj in 0..<tilesY {
            for ti in 0..<tilesX {
                if job.cancel.cancelled { return .cancelled }
                let px0 = ti * tileSize
                let py0 = tj * tileSize
                let px1 = min(px0 + tileSize, W)
                let py1 = min(py0 + tileSize, H)

                let err: String? = autoreleasepool { () -> String? in
                    let tw = px1 - px0
                    let th = py1 - py0

                    // Fenêtre de la tuile dans le repère NDC de l'image complète
                    let x0 = Float(px0) / Float(W) * 2 - 1
                    let x1 = Float(px1) / Float(W) * 2 - 1
                    let yTop = 1 - Float(py0) / Float(H) * 2
                    let yBot = 1 - Float(py1) / Float(H) * 2
                    let sx = 2 / (x1 - x0)
                    let sy = 2 / (yTop - yBot)
                    let tx = -(x1 + x0) / (x1 - x0)
                    let ty = -(yTop + yBot) / (yTop - yBot)
                    let crop = simd_float4x4(columns: (
                        SIMD4<Float>(sx, 0, 0, 0),
                        SIMD4<Float>(0, sy, 0, 0),
                        SIMD4<Float>(0, 0, 1, 0),
                        SIMD4<Float>(tx, ty, 0, 1)))
                    var rp = job.render
                    rp.viewProj = crop * job.render.viewProj
                    rp.invViewProj = rp.viewProj.inverse      // pour le ciel de cette tuile

                    let cd = MTLTextureDescriptor()
                    cd.textureType = .type2DMultisample
                    cd.pixelFormat = .rgba16Unorm
                    cd.width = tw
                    cd.height = th
                    cd.sampleCount = 4
                    cd.usage = .renderTarget
                    cd.storageMode = .private

                    let dpd = MTLTextureDescriptor()
                    dpd.textureType = .type2DMultisample
                    dpd.pixelFormat = .depth32Float
                    dpd.width = tw
                    dpd.height = th
                    dpd.sampleCount = 4
                    dpd.usage = .renderTarget
                    dpd.storageMode = .private

                    let rd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Unorm,
                                                                      width: tw, height: th,
                                                                      mipmapped: false)
                    rd.usage = [.renderTarget, .shaderRead]
                    rd.storageMode = .shared

                    guard let colorMS = device.makeTexture(descriptor: cd),
                          let depthMS = device.makeTexture(descriptor: dpd),
                          let resolve = device.makeTexture(descriptor: rd),
                          let cmd = queue.makeCommandBuffer() else {
                        return "Mémoire GPU insuffisante pour une tuile de rendu."
                    }

                    let pass = MTLRenderPassDescriptor()
                    pass.colorAttachments[0].texture = colorMS
                    pass.colorAttachments[0].resolveTexture = resolve
                    pass.colorAttachments[0].loadAction = .clear
                    pass.colorAttachments[0].storeAction = .multisampleResolve
                    pass.colorAttachments[0].clearColor = MTLClearColor(red: Double(job.sky.x),
                                                                        green: Double(job.sky.y),
                                                                        blue: Double(job.sky.z),
                                                                        alpha: 1)
                    pass.depthAttachment.texture = depthMS
                    pass.depthAttachment.loadAction = .clear
                    pass.depthAttachment.clearDepth = 1.0
                    pass.depthAttachment.storeAction = .dontCare

                    guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else {
                        return "Impossible de créer l'encodeur de rendu."
                    }
                    enc.setRenderPipelineState(pso)
                    enc.setDepthStencilState(depthState)
                    enc.setCullMode(.none)
                    enc.setVertexBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
                    enc.setFragmentBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
                    enc.setVertexTexture(hf, index: 0)
                    enc.setFragmentTexture(hf, index: 0)

                    let margin: Float = 0.003
                    for b in boxes {
                        if !b.always &&
                            (b.maxX < x0 - margin || b.minX > x1 + margin ||
                             b.maxY < yBot - margin || b.minY > yTop + margin) { continue }
                        var ch = ChunkParams(originX: UInt32(b.ox), originY: UInt32(b.oy),
                                             cells: UInt32(chunkCells), pad: 0)
                        enc.setVertexBytes(&ch, length: MemoryLayout<ChunkParams>.stride, index: 1)
                        enc.drawIndexedPrimitives(type: .triangle,
                                                  indexCount: 6 * chunkCells * chunkCells,
                                                  indexType: .uint32,
                                                  indexBuffer: indexBuf,
                                                  indexBufferOffset: 0)
                    }

                    // Ciel : dessiné après le relief, uniquement là où il n'y a pas de terrain
                    if skyOn {
                        enc.setRenderPipelineState(skyPso)
                        enc.setDepthStencilState(skyDepthState)
                        enc.setFragmentBytes(&rp, length: MemoryLayout<RenderParams>.stride, index: 0)
                        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                    }
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    if cmd.status == .error {
                        return "Erreur GPU pendant le rendu : \(cmd.error?.localizedDescription ?? "inconnue")"
                    }

                    let base = out + (py0 * W + px0) * 8
                    resolve.getBytes(base, bytesPerRow: W * 8,
                                     from: MTLRegionMake2D(0, 0, tw, th), mipmapLevel: 0)
                    return nil
                }
                if let e = err { return .failed(e) }

                renderDone += 1
                let f = Double(renderDone) / Double(totalRender)
                let elapsed = CACurrentMediaTime() - t2
                let eta = f > 0.01 ? elapsed * (1 - f) / f : 0
                report(0.55 + 0.40 * f,
                       "Étape 2/3 · Rendu \(W)×\(H) · \(Int(f * 100)) % · reste ≈ \(fmtDuration(eta))")
            }
        }

        // ---------- Étape 3 : encodage du fichier ----------
        if job.cancel.cancelled { return .cancelled }
        report(0.95, "Étape 3/3 · Encodage \(job.format.label) (peut prendre plusieurs minutes)…", force: true)
        guard let (file, note) = exportImage(buffer: out, width: W, height: H,
                                             format: job.format, quality: job.quality,
                                             url: job.url) else {
            return .failed("l'encodage du fichier a échoué (essaie PNG ou TIFF, ou une résolution plus basse).")
        }
        return .done(file, note)
    }
}

// MARK: - Vue Metal avec gestion souris / clavier

final class FractalView: MTKView {
    var model: FractalModel!
    var renderer: Renderer?
    private var captured = false

    override var acceptsFirstResponder: Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.makeFirstResponder(self)
    }

    override func resignFirstResponder() -> Bool {
        model?.keys.removeAll()
        return super.resignFirstResponder()
    }

    // Pendant un rendu offline, la vue directe ignore les entrées
    override func hitTest(_ point: NSPoint) -> NSView? {
        if model?.offlineBusy == true { return nil }
        return super.hitTest(point)
    }

    // --- Capture de la souris (mode exploration) ---

    private func setCaptured(_ on: Bool) {
        guard on != captured else { return }
        captured = on
        _ = associateCursor?(on ? 0 : 1)
        if on { NSCursor.hide() } else { NSCursor.unhide() }
        window?.acceptsMouseMovedEvents = on
        model.captured = on
    }

    func releaseCapture() { setCaptured(false) }

    func syncCapture() {
        if model.mode != .explore && captured { setCaptured(false) }
    }

    // --- Outils ---

    /// Écart (en unités complexes) entre le centre de la vue et le point situé sous le curseur
    /// (intersection rayon / plan y = 0). Un écart reste précis même à très fort zoom.
    private func pickOffset(_ p: NSPoint) -> SIMD2<Double>? {
        let nx = Float(p.x / max(bounds.width, 1) * 2 - 1)
        let ny = Float(p.y / max(bounds.height, 1) * 2 - 1)
        let inv = model.lastViewProj.inverse
        var a = inv * SIMD4<Float>(nx, ny, 0, 1)
        var b = inv * SIMD4<Float>(nx, ny, 1, 1)
        a /= a.w
        b /= b.w
        let d = b - a
        guard abs(d.y) > 1e-6 else { return nil }
        let t = -a.y / d.y
        guard t > 0 else { return nil }
        let wx = Double(a.x + d.x * t)
        let wz = Double(a.z + d.z * t)
        return SIMD2(wx * model.viewSize / 2, -wz * model.viewSize / 2)
    }

    private func clampedSize(_ s: Double) -> Double { min(max(s, minViewSize), 8.0) }

    private func zoom(factor: Double, at p: NSPoint) {
        let newSize = clampedSize(model.viewSize * factor)
        let f = newSize / model.viewSize
        // nouveau centre = centre + (point visé - centre) * (1 - f)
        if let o = pickOffset(p) {
            model.shiftCenter(dx: o.x * (1 - f), dy: o.y * (1 - f))
        }
        model.viewSize = newSize
    }

    private func rotate(_ e: NSEvent) {
        let a = model.azimuth - Double(e.deltaX) * 0.01
        model.azimuth = atan2(sin(a), cos(a))
        model.elevation = min(max(model.elevation + Double(e.deltaY) * 0.01, 0.05), 1.55)
    }

    private func pan(_ e: NSEvent) {
        let k = 2 * model.distance * tan(model.orbitFov / 2) / Double(max(bounds.height, 1))
        let ky = k / max(sin(model.elevation), 0.25)
        let a = model.azimuth
        let dX = Double(e.deltaX), dY = Double(e.deltaY)
        let shiftX = cos(a) * dX * k + sin(a) * dY * ky
        let shiftZ = -sin(a) * dX * k + cos(a) * dY * ky
        model.shiftCenter(dx: -shiftX * model.viewSize / 2, dy: shiftZ * model.viewSize / 2)
    }

    private func look(_ e: NSEvent) {
        // Touche L maintenue : on déplace la lumière au lieu de la caméra
        if model.keys.contains(37) {
            model.moveLight(dx: Double(e.deltaX), dy: Double(e.deltaY))
            return
        }
        model.yaw += Double(e.deltaX) * 0.003
        model.pitch = min(max(model.pitch - Double(e.deltaY) * 0.003, -1.5), 1.5)
    }

    // --- Souris ---

    override func mouseDown(with e: NSEvent) {
        window?.makeFirstResponder(self)
        if model.mode == .explore {
            setCaptured(true)
            return
        }
        let p = convert(e.locationInWindow, from: nil)
        if e.modifierFlags.contains(.shift), model.kind == .mandelbrot, let o = pickOffset(p) {
            model.juliaX = model.centerX + o.x
            model.juliaY = model.centerY + o.y
            model.animateJulia = false
            model.kind = .julia
            model.resetView()
        } else if e.clickCount == 2 {
            zoom(factor: 0.5, at: p)
        }
    }

    override func mouseDragged(with e: NSEvent) {
        if model.mode == .explore { look(e); return }
        if model.keys.contains(37) {                 // L + glisser : déplacer la lumière
            model.moveLight(dx: Double(e.deltaX), dy: Double(e.deltaY))
            return
        }
        let rotating = (model.mouseMode == .rotate) != e.modifierFlags.contains(.option)
        if rotating { rotate(e) } else { pan(e) }
    }

    override func rightMouseDragged(with e: NSEvent) {
        if model.mode == .explore { look(e) } else { rotate(e) }
    }

    override func otherMouseDragged(with e: NSEvent) {
        if model.mode == .explore { look(e) } else { rotate(e) }
    }

    override func mouseMoved(with e: NSEvent) {
        if captured && model.mode == .explore { look(e) }
    }

    override func scrollWheel(with e: NSEvent) {
        let raw = abs(e.scrollingDeltaY) >= abs(e.scrollingDeltaX) ? e.scrollingDeltaY : e.scrollingDeltaX
        let dy = Double(raw) * (e.hasPreciseScrollingDeltas ? 0.01 : 0.1)
        if model.mode == .explore {
            model.viewSize = clampedSize(model.viewSize * exp(-dy))
        } else if e.modifierFlags.contains(.option) {
            model.distance = min(max(model.distance * exp(-dy), 0.25), 8.0)
        } else {
            zoom(factor: exp(-dy), at: convert(e.locationInWindow, from: nil))
        }
    }

    override func magnify(with e: NSEvent) {
        let f = max(0.1, 1.0 - Double(e.magnification))
        if model.mode == .explore {
            model.viewSize = clampedSize(model.viewSize * f)
        } else {
            zoom(factor: f, at: convert(e.locationInWindow, from: nil))
        }
    }

    // --- Clavier (codes physiques : ZQSD sur AZERTY = WASD sur QWERTY) ---

    override func keyDown(with e: NSEvent) {
        if model.offlineBusy { return }
        if e.modifierFlags.contains(.command) { super.keyDown(with: e); return }
        model.shift = e.modifierFlags.contains(.shift)
        switch e.keyCode {
        case 53: // Échap
            if captured { setCaptured(false) }
            else if model.mode == .explore { model.mode = .orbit }
        case 14: // E
            if !e.isARepeat {
                model.mode = (model.mode == .explore) ? .orbit : .explore
                if model.mode == .explore { setCaptured(true) }
            }
        default:
            model.keys.insert(e.keyCode)
        }
    }

    override func keyUp(with e: NSEvent) {
        model.keys.remove(e.keyCode)
        model.shift = e.modifierFlags.contains(.shift)
    }

    override func flagsChanged(with e: NSEvent) {
        model.shift = e.modifierFlags.contains(.shift)
    }
}

struct MetalContainer: NSViewRepresentable {
    let model: FractalModel

    func makeNSView(context: Context) -> FractalView {
        let dev = MTLCreateSystemDefaultDevice()
        let v = FractalView(frame: .zero, device: dev)
        v.colorPixelFormat = .bgra8Unorm
        v.depthStencilPixelFormat = .depth32Float
        if let dev = dev, dev.supportsTextureSampleCount(4) { v.sampleCount = 4 }   // MSAA 4×
        v.clearColor = MTLClearColor(red: 0.03, green: 0.03, blue: 0.06, alpha: 1)
        v.clearDepth = 1.0
        v.preferredFramesPerSecond = 60
        v.model = model
        v.renderer = Renderer(view: v, model: model)
        v.delegate = v.renderer
        v.renderer?.onFrame = { [weak v] in v?.syncCapture() }
        model.renderer = v.renderer

        // Toujours rendre la souris si l'app ou la fenêtre perd le focus
        NotificationCenter.default.addObserver(forName: NSApplication.didResignActiveNotification,
                                               object: nil, queue: .main) { [weak v] _ in
            v?.releaseCapture()
        }
        NotificationCenter.default.addObserver(forName: NSWindow.didResignKeyNotification,
                                               object: nil, queue: .main) { [weak v] _ in
            v?.releaseCapture()
        }
        return v
    }

    func updateNSView(_ nsView: FractalView, context: Context) {}
}

// MARK: - Interface SwiftUI

struct JuliaPreset: Identifiable {
    let name: String
    let x: Double
    let y: Double
    var id: String { name }
}

struct ControlPanel: View {
    @ObservedObject var model: FractalModel

    static let presets = [
        JuliaPreset(name: "Original (-0.7621, -0.0801)", x: -0.7621, y: -0.0801),
        JuliaPreset(name: "Dentelle (-0.8, 0.156)", x: -0.8, y: 0.156),
        JuliaPreset(name: "Spirale (0.285, 0.01)", x: 0.285, y: 0.01),
        JuliaPreset(name: "Dragon (-0.835, -0.2321)", x: -0.835, y: -0.2321),
        JuliaPreset(name: "Lapin (-0.123, 0.745)", x: -0.123, y: 0.745),
        JuliaPreset(name: "Poussière (0.355, 0.355)", x: 0.355, y: 0.355)
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Picker("Mode", selection: $model.mode) {
                    ForEach(ViewMode.allCases) { m in Text(m.label).tag(m) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Picker("Fractale", selection: $model.kind) {
                    ForEach(FractalKind.allCases) { k in Text(k.label).tag(k) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                if model.kind == .julia { juliaSection }

                if model.mode == .orbit { cameraSection } else { exploreSection }

                lightSection
                iterationSection
                reliefSection
                colorSection
                qualitySection
                exportSection

                Button("Réinitialiser la vue") { model.resetView() }
                infoSection
            }
            .padding()
        }
        .disabled(model.offlineBusy)
    }

    private func slider(_ title: String, _ value: Binding<Double>,
                        _ range: ClosedRange<Double>, _ fmt: String = "%.3f") -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(title) : \(String(format: fmt, value.wrappedValue))").font(.caption)
            Slider(value: value, in: range)
        }
    }

    private var zoomSlider: some View {
        let b = Binding<Double>(get: { log10(model.viewSize) },
                                set: { model.viewSize = pow(10, $0) })
        return VStack(alignment: .leading, spacing: 2) {
            Text(String(format: "Zoom fractal : ×%.3g", 3.5 / model.viewSize)).font(.caption)
            Slider(value: b, in: log10(minViewSize)...log10(8.0))
        }
    }

    private var juliaSection: some View {
        GroupBox("Paramètre c de Julia") {
            VStack(alignment: .leading, spacing: 8) {
                slider("Re(c)", $model.juliaX, -2...2, "%.4f")
                slider("Im(c)", $model.juliaY, -2...2, "%.4f")
                Menu("Présélections") {
                    ForEach(Self.presets) { p in
                        Button(p.name) {
                            model.animateJulia = false
                            model.juliaX = p.x
                            model.juliaY = p.y
                        }
                    }
                }
                Toggle("Animer c", isOn: $model.animateJulia)
            }
        }
    }

    private var cameraSection: some View {
        GroupBox("Caméra") {
            VStack(alignment: .leading, spacing: 8) {
                slider("Distance", $model.distance, 0.25...8, "%.2f")
                slider("Rotation (azimut)", $model.azimuth, -Double.pi...Double.pi, "%.2f rad")
                slider("Inclinaison", $model.elevation, 0.05...1.55, "%.2f rad")
                Toggle("Rotation automatique", isOn: $model.autoRotate)
                Picker("Souris", selection: $model.mouseMode) {
                    ForEach(MouseMode.allCases) { m in Text(m.label).tag(m) }
                }
                .pickerStyle(.segmented)
                zoomSlider
            }
        }
    }

    private var exploreSection: some View {
        GroupBox("Exploration") {
            VStack(alignment: .leading, spacing: 8) {
                slider("Vitesse de marche", $model.walkSpeed, 0.05...1.0, "%.2f")
                slider("Hauteur des yeux", $model.eyeHeight, 0.01...0.2, "%.3f")
                slider("Champ de vision", $model.exploreFov, 50...110, "%.0f°")
                zoomSlider
            }
        }
    }

    private var lightSection: some View {
        GroupBox("Lumière et ciel") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Type de lumière", selection: $model.lightLamp) {
                    Text("Soleil").tag(false)
                    Text("Lampe").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                slider("Azimut", $model.lightAz, -Double.pi...Double.pi, "%.2f rad")
                slider("Élévation", $model.lightEl, -0.35...1.55, "%.2f rad")
                if model.lightLamp {
                    slider("Distance de la lampe", $model.lightDist, 0.2...6, "%.2f")
                }
                slider("Intensité", $model.lightIntensity, 0...2, "%.2f")
                slider("Taille du soleil / douceur", $model.sunSize, 0.005...0.15, "%.3f")

                Divider()
                Toggle("Ciel réaliste", isOn: $model.skyRealistic)
                if model.skyRealistic {
                    Toggle("Nuages", isOn: $model.cloudsOn)
                    if model.cloudsOn {
                        slider("Couverture", $model.cloudCover, 0...1, "%.2f")
                        Toggle("Nuages animés", isOn: $model.cloudAnimate)
                    }
                } else {
                    Toggle("Ciel de nuit", isOn: $model.nightSky)
                }
                Text("Astuce : maintiens L et glisse dans la vue pour déplacer la lumière.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var iterationSection: some View {
        GroupBox("Itérations") {
            VStack(alignment: .leading, spacing: 8) {
                slider("Base", $model.baseIter, 50...3000, "%.0f")
                Toggle("Augmenter avec le zoom", isOn: $model.autoIter)
                Text("Effectif : \(model.effectiveIter)").font(.caption)
            }
        }
    }

    private var reliefSection: some View {
        GroupBox("Relief") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Hauteur", selection: $model.heightMode) {
                    ForEach(HeightMode.allCases) { m in Text(m.label).tag(m) }
                }
                .pickerStyle(.segmented)
                slider("Amplitude", $model.heightScale, 0.05...1.5)
                slider("Exposant", $model.exponent, 0.1...1.0)
            }
        }
    }

    private var colorSection: some View {
        GroupBox("Couleurs") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Palette", selection: $model.palette) {
                    ForEach(0..<paletteNames.count, id: \.self) { i in
                        Text(paletteNames[i]).tag(i)
                    }
                }
                Picker("Colorier selon", selection: $model.colorMode) {
                    ForEach(ColorMode.allCases) { m in Text(m.label).tag(m) }
                }
                .pickerStyle(.segmented)
                if model.colorMode == .iterations {
                    slider("Fréquence", $model.colorFreq, 0.005...0.2)
                    slider("Décalage", $model.colorOffset, 0...1)
                }
            }
        }
    }

    private var qualitySection: some View {
        GroupBox("Qualité (temps réel)") {
            VStack(alignment: .leading, spacing: 8) {
                Text("Grille").font(.caption)
                Picker("Grille", selection: $model.gridSize) {
                    ForEach([512, 1024, 1536, 2048], id: \.self) { s in Text("\(s)²").tag(s) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                slider("Densité au centre", $model.centerDensity, 0...0.95, "%.2f")

                Text("Suréchantillonnage fractal").font(.caption)
                Picker("Suréchantillonnage", selection: $model.ssaa) {
                    ForEach([1, 2, 3], id: \.self) { s in Text("\(s)×").tag(s) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text("Ombres (pas de lancer de rayon)").font(.caption)
                Picker("Ombres", selection: $model.shadowSteps) {
                    Text("Aucune").tag(0)
                    Text("32").tag(32)
                    Text("64").tag(64)
                    Text("128").tag(128)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text("Occlusion ambiante").font(.caption)
                Picker("Occlusion ambiante", selection: $model.aoLevel) {
                    Text("Aucune").tag(0)
                    Text("Normale").tag(1)
                    Text("Haute").tag(2)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Toggle("Raffinement progressif", isOn: $model.adaptive)
                Toggle("Fil de fer", isOn: $model.wireframe)
            }
        }
    }

    private var memoryEstimate: some View {
        let size = outputSizes[min(max(model.offSizeIndex, 0), outputSizes.count - 1)]
        let gpu = Double(model.offGrid) * Double(model.offGrid) * 8
        let img = Double(size.w) * Double(size.h) * 8
        let warn = model.gpuWorkingSet > 0 && gpu > 0.8 * model.gpuWorkingSet
        return VStack(alignment: .leading, spacing: 2) {
            Text(String(format: "Mémoire : relief %.1f Go (GPU) · image %.1f Go (RAM)",
                        gpu / 1e9, img / 1e9))
                .font(.caption2)
                .foregroundStyle(warn ? Color.orange : Color.secondary)
            if warn {
                Text("Dépasse la mémoire GPU recommandée : choisis une grille plus petite.")
                    .font(.caption2)
                    .foregroundStyle(Color.orange)
            }
        }
    }

    private var exportSection: some View {
        GroupBox("Export haute qualité (rendu offline)") {
            VStack(alignment: .leading, spacing: 8) {
                Text("Utilise la vue actuelle : caméra, relief, palette, lumière, ciel, zoom profond…")
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                Text("Résolution de l'image").font(.caption)
                Picker("Résolution", selection: $model.offSizeIndex) {
                    ForEach(outputSizes) { s in Text(s.name).tag(s.id) }
                }
                .labelsHidden()

                Text("Grille du relief").font(.caption)
                Picker("Grille du relief", selection: $model.offGrid) {
                    ForEach([4096, 8192, 12288, 16384], id: \.self) { s in Text("\(s)²").tag(s) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                VStack(alignment: .leading, spacing: 2) {
                    Text("Itérations : \(Int(model.offIter))").font(.caption)
                    Slider(value: $model.offIter, in: 1000...50000, step: 1000)
                }

                Text("Suréchantillonnage fractal").font(.caption)
                Picker("Suréchantillonnage", selection: $model.offSsaa) {
                    ForEach([1, 2], id: \.self) { s in Text("\(s)×").tag(s) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text("Ombres (pas de lancer de rayon)").font(.caption)
                Picker("Ombres", selection: $model.offShadow) {
                    Text("Aucune").tag(0)
                    Text("128").tag(128)
                    Text("256").tag(256)
                    Text("512").tag(512)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text("Occlusion ambiante").font(.caption)
                Picker("Occlusion ambiante", selection: $model.offAO) {
                    Text("Aucune").tag(0)
                    Text("Normale").tag(1)
                    Text("Haute").tag(2)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text("Format").font(.caption)
                Picker("Format", selection: $model.offFormat) {
                    ForEach(ExportFormat.allCases) { f in Text(f.label).tag(f) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                if model.offFormat == .heic {
                    slider("Qualité HEIC", $model.offQuality, 0.5...1.0, "%.2f")
                }

                memoryEstimate

                Button("Lancer le rendu offline…") { model.startOffline() }
                    .disabled(model.offlineBusy)

                if !model.offlineBusy && !model.offlineStatus.isEmpty {
                    Text(model.offlineStatus)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                if let url = model.lastExportURL {
                    Button("Afficher dans le Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([url])
                    }
                }
            }
        }
    }

    private var infoSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(String(format: "Centre : %.15g %+.15g i", model.centerX, model.centerY))
            Text(String(format: "Zoom : ×%.3g", 3.5 / model.viewSize))
            Text(model.precisionNote)
                .foregroundStyle(.secondary)
            Divider()
            if model.mode == .orbit {
                Text("Glisser : déplacer (ou tourner)\nClic droit / ⌥ + glisser : l'inverse\nMolette : zoom fractal\n⌥ + molette ou W/S : distance caméra\nFlèches : tourner\nL + glisser : déplacer la lumière\nDouble-clic : zoom ×2\n⇧ + clic (Mandelbrot) : Julia ici\nE : mode exploration")
                    .foregroundStyle(.secondary)
            } else {
                Text("Clic dans la vue : capturer la souris\nÉchap : libérer la souris\nZQSD / WASD / flèches : marcher\n⇧ : courir · Espace : sauter\nMolette : changer d'échelle\nL + souris : déplacer la lumière\nE : retour en orbite")
                    .foregroundStyle(.secondary)
            }
        }
        .font(.caption)
    }
}

struct ExploreHUD: View {
    @ObservedObject var model: FractalModel

    var body: some View {
        ZStack {
            Image(systemName: "plus")
                .font(.system(size: 20, weight: .ultraLight))
                .foregroundStyle(.white.opacity(0.8))
                .shadow(color: .black, radius: 2)
            VStack(alignment: .leading, spacing: 4) {
                Text(String(format: "Position : %.15g %+.15g i", model.centerX, model.centerY))
                Text(String(format: "Échelle : ×%.3g", 3.5 / model.viewSize))
                Text(model.captured ? "Échap : libérer la souris"
                                    : "Cliquer dans la vue pour capturer la souris")
                Text("ZQSD / WASD / flèches : marcher · ⇧ : courir · Espace : sauter · Molette : échelle · L : lumière · E : quitter")
            }
            .font(.caption.monospaced())
            .foregroundStyle(.white)
            .shadow(color: .black, radius: 2)
            .padding(12)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .allowsHitTesting(false)
    }
}

struct OfflineBar: View {
    @ObservedObject var model: FractalModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Rendu offline en cours")
                .font(.headline)
            Text(model.offlineStatus)
                .font(.caption)
                .lineLimit(2)
            ProgressView(value: model.offlineProgress)
            HStack {
                Text("\(Int(model.offlineProgress * 100)) %")
                    .font(.caption.monospacedDigit())
                Spacer()
                Button("Annuler") { model.cancelOffline() }
            }
        }
        .padding(14)
        .frame(maxWidth: 560)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
        .padding(20)
    }
}

struct ContentView: View {
    @StateObject private var model = FractalModel()

    var body: some View {
        HStack(spacing: 0) {
            MetalContainer(model: model)
                .overlay {
                    if model.mode == .explore { ExploreHUD(model: model) }
                }
                .overlay(alignment: .bottom) {
                    if model.offlineBusy { OfflineBar(model: model) }
                }
            Divider()
            ControlPanel(model: model)
                .frame(width: 300)
        }
        .frame(minWidth: 1000, minHeight: 650)
    }
}

@main
struct Fractal3DApp: App {
    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        DispatchQueue.main.async {
            NSApplication.shared.activate(ignoringOtherApps: true)
        }
    }

    var body: some Scene {
        WindowGroup("Fractales 3D") {
            ContentView()
        }
    }
}
