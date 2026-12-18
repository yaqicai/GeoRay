# GeoRay project page

Static project page of *Exploring Geometric Pretraining for X-ray Prohibited Item Detection* ([arXiv:2612.28437](https://arxiv.org/abs/2612.28437)).
Plain HTML/CSS/JS, no build step; every number is in `assets/data/manifest.js`.

```
index.html              page content (all text lives here)
styles.css              tokens, layout, sections
explorer.js / .css      "same scan, switch model" component  (data-explorer="hero|energy|cross|edges|detect|query")
charts.js / .css        SVG charts and tables drawn from the manifest
app.js                  nav, scroll reveal, lightbox, scan/edge slider, BibTeX copy, "coming soon" links
assets/data/manifest.js every number on the page + panel lists  (window.GEORAY_DATA)
assets/panels/<set>/    r<row>_<model>.webp tiles, 1200 px wide, rendered from the source data of the paper figures
assets/figures/         pipeline figure
assets/brand/           logos, favicon, preview.png (link preview, 1200 x 630)
.nojekyll               serve files as-is on GitHub Pages
```

## Preview locally

```bash
python3 -m http.server 8765
```

Then open http://localhost:8765.

## Deploy to GitHub Pages

The page is served from the `website` branch of `yaqicai/GeoRay` (the code lives on `main`):
**Settings → Pages → Deploy from a branch → `website` / `(root)`**, which serves
`https://yaqicai.github.io/GeoRay/`. All asset paths are relative; `og:url`, `og:image` and
`twitter:image` are absolute and assume that address.

## Updating content

- Numbers: edit `assets/data/manifest.js` only; charts and tables re-render from it.
