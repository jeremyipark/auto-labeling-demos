# auto-labeling-demos

Auto-labeling demos for robotics and physical AI: masks and labels for every frame, reproducible end to end.

| Project | What it does | Key model |
|---|---|---|
| **[robotics_multiview](robotics_multiview/)** | Labels four time-synced cameras on a two-armed robot (overhead, low, both wrists) with one color per class across views. When one camera misses an object that the others see, Qwen boxes it and SAM masks it again. | [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) + [`qwen3.8-27b`](https://vlm.run/gateway/models/qwen-qwen3.8-27b) |

<p align="center">
  <a href="robotics_multiview/"><img src="robotics_multiview/readme_images/flowchart.png" width="800" alt="Auto-labeling for Robotics in three steps on the low camera: 1, SAM 3.1 masks the scene but misses the cereal box behind the bowl; 2, Qwen draws a box where the cereal box is; 3, SAM masks the cereal box from that box"></a>
</p>

### Robotics Multi-View

<p align="center">
  <a href="robotics_multiview/"><img src="robotics_multiview/readme_images/robotics_multiview_demo_thumbnail.jpg" width="600" alt="Four camera views in a 2x2 grid (overhead, low, left wrist, right wrist), each with colored masks and name tags; $0.42 total cost for the 16 s video using SAM 3.1 + Qwen3.8"></a>
</p>

## Run

Each project has its own README with setup and instructions. Every model call goes through the [VLM Run Gateway](https://www.vlm.run/gateway): get a key at [app.vlm.run](https://app.vlm.run/sign-in) and put it in `.env` here (`cp .env.example .env`). ffmpeg is required.

```bash
pip install -r requirements.txt   # or each project's environment.yml
```

## License

[Apache-2.0](LICENSE). Datasets keep their own licenses; each project's README names its source.
