# Offline algorithm experiments

This directory is separate from the production web application. The API always
runs the custom visual-feature and layout-constraint algorithm; Pixel Difference
and ORB are experiment baselines only and are not selectable product features.

## Dataset layout

Put each screenshot pair in matching folders:

```
dataset/
  baseline/
    case_001.png
  test/
    case_001.png
  ground_truth/
    case_001.json
```

Each ground-truth JSON contains manually annotated defect boxes:

```json
{
  "boxes": [
    {"x": 120, "y": 80, "width": 160, "height": 60, "type": "offset"}
  ]
}
```

Use identical baseline/test pairs and viewport dimensions for all methods.
Record the generated JSON and elapsed time for each method. Pixel Difference
and ORB are standalone standard baselines; `run_ours.py` calls the production
pipeline rather than maintaining a second copy of the custom algorithm.

## Commands

Run from the repository root:

```bash
python -m backend.experiments.pixel_difference dataset/baseline/case_001.png dataset/test/case_001.png
python -m backend.experiments.orb_matching dataset/baseline/case_001.png dataset/test/case_001.png
python -m backend.experiments.run_ours dataset/baseline/case_001.png dataset/test/case_001.png
```

Ground-truth annotations are kept separate from algorithm outputs. Evaluate
precision, recall, F1 and IoU only after a consistent box-matching rule and
IoU threshold have been fixed for the whole experiment.
