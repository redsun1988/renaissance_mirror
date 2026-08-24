# Reference images

Drop Renaissance-era images containing one or more people here (`.jpg`, `.jpeg`, `.png`, `.bmp`,
`.webp`). Each is analyzed once at startup (pose + segmentation, cached under `.cache/references/`
so restarts are fast) and becomes a candidate the live camera feed can be matched against.

To populate this folder automatically from Wikimedia Commons public-domain paintings:

```
python scripts/fetch_wikimedia_references.py --max-images 1000
```

See that script's `--help` for rate-limit/delay tuning; it downloads slowly and resumes safely if
interrupted (already-downloaded files are skipped).
