# Renaissance Pose Mirror

Real-time webcam app that finds the closest-matching Renaissance-era painting to the person(s)
in frame (by pose, and optionally gender/expression/face-similarity/dominant color), highlights
how close each body part's pose is (red -> yellow -> green), and saves a side-by-side collage on
SPACE - camera crop next to a matching crop of the reference painting.

## Setup

```
pip install -r requirements.txt
pip install -r requirements-optional.txt   # optional: gender/emotion/face-similarity matching
```

Put Renaissance-era reference images (people, single or multiple) in `references/`. See
`references/README.md` and `scripts/fetch_wikimedia_references.py` for downloading a starter set
from Wikimedia Commons.

## Run

Interactive start menu (camera picker, batch photo processing, settings) - recommended:

```
python menu.py
```

Direct CLI, for scripted/automated use:

```
python main.py [--camera-index 0] [--no-match-gender] [--no-match-color] [--collage-layout vertical] ...
```

Run `python main.py --help` for the full flag list.

## Controls (live camera window)

- `SPACE` - save a collage (camera crop | matching reference crop) to `output/`.
- `Q` or `Esc` - quit.

## How matching works

Every ~1 second, a background thread runs YOLO11 pose + segmentation on the camera frame,
extracts one rotation/scale-invariant angle per body part, and compares that against every
reference image's precomputed people (Hungarian algorithm, so multi-person scenes are matched
optimally). Body parts not visible in either the camera or the reference are simply skipped, not
penalized. Optional gender/facial-expression/face-similarity (needs `deepface`) and dominant-color
signals are blended in at a lower weight, pose always dominant. The best-matching reference stays
selected until a better one is found; the live contour overlay recolors per body part as the pose
gets closer to (or further from) that reference.
