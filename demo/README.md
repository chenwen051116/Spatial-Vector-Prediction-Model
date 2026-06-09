# Demo portals & AprilTag tooling

Interactive Flask apps that run the full pipeline — **v6 VLM → correction MLP → optional
z-anchor → vector overlay** — plus the AprilTag tools from the data-capture phase.

| File | Purpose |
|------|---------|
| `demo_v6_portal.py` | upload an image, optionally click to set the vector center anchor; draws the predicted vector |
| `demo_apriltag_portal.py` | detects `tag36h11` markers, recovers metric 3D via `solvePnP`, overlays the vector at the tag midpoint |
| `demo_inset_portal.py` | portal variant with an inset detail view |
| `web_portal_v6.py`, `web_demo.py` | earlier web front-ends |
| `run_web_portal.py`, `upload_portal.py` | launchers / upload helpers |
| `apriltag_finder.py` | standalone AprilTag detection / pose utility |
| `gen_corners.py` | generate printable AprilTag corner sheets for capture |

## Run

```bash
python demo_v6_portal.py          # then open http://localhost:5008
python demo_apriltag_portal.py    # then open http://localhost:5007
```

## Configure

The portals load the trained weights from constants near the top of the file, e.g. in
`demo_v6_portal.py`:

```python
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
MLP_CKPT   = PROJECT / "correction_mlp/checkpoints_v6/best.pt"
```

`PROJECT` resolves to the repo root automatically. Point these at your trained v6 adapter
(see [`../qwen3_vl_spatial/README.md`](../qwen3_vl_spatial/README.md)) and correction MLP
(see [`../correction_mlp/README.md`](../correction_mlp/README.md)). Needs `flask` and
`opencv-contrib-python` (for AprilTag detection).

**z-anchoring:** because a single image is scale-ambiguous in depth, the portals support three
anchoring modes (reference depth, direct scale, z-offset). The directional prediction is reliable
without anchoring; supply any reference depth (known object size, depth reading, or an AprilTag)
to also fix absolute position.
