# Project website

Static site for GitHub Pages (no build step). Open `index.html` locally with any static server, e.g.

    cd docs && python3 -m http.server 8000

To publish: repository Settings → Pages → Source "Deploy from a branch" → branch `website`, folder `/docs`.

- `assets/video/` short MP4 clips converted from the final presentation GIFs
- `assets/img/` lab frames, pipeline figure, slide images
- `js/hero.js` three.js replay of the *Capped double bridge* preset (three.js r160 vendored from `web/vendor`)
- `js/main.js` scroll effects and the small interactive diagrams (IK branches, RRT-Connect, time scaling, two-view check)
