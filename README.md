# auto-labeling-demos

Auto-labeling demos for physical AI.

| Project | What it does | Key model |
|---|---|---|
| **[robotics_multiview](robotics_multiview/)** | Labels four time-synced robot cameras with one color per class. Qwen points SAM at objects one camera missed. | [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) + [`qwen3.8-27b`](https://vlm.run/gateway/models/qwen-qwen3.8-27b) |
| **[robotics_action_labeling](robotics_action_labeling/)** | Discovers object and action vocabularies from BridgeData V2 episodes, then segments, names, and timeline-labels atomic robot actions. | [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) + [`qwen4-35b-a3b`](https://vlm.run/gateway/models/qwen-qwen4-35b-a3b) |

### Robotics Multi-View

<p align="center">
  <a href="robotics_multiview/"><img src="robotics_multiview/readme_images/robotics_multiview_demo_thumbnail.jpg" width="600" alt="Four camera views in a 2x2 grid (overhead, low, left wrist, right wrist), each with colored masks and name tags; the left wrist holds the cereal box over a cup next to a spoon, the right wrist closes on the apple; $0.61 for 64 s of video (4 cameras × 16 s) using SAM 3.1 + Qwen3.8"></a>
  <br>
  <sub>Dataset: <a href="https://huggingface.co/datasets/lerobot/FineART">FineART dataset</a> (CC BY 4.0)</sub>
</p>

### Robotics Action Labeling

<p align="center">
  <a href="robotics_action_labeling/"><img src="robotics_action_labeling/readme_images/thumbnail.png" width="600" alt="Action Labeling with Qwen 4 on BridgeData V2: segmented toy kitchen tabletop with masks and a full-width Action Timeline below; $0.020 for a 15.2 s video (masks and actions using SAM 3.1 + Qwen 4)"></a>
  <br>
  <sub>Data: <a href="https://rail-berkeley.github.io/bridgedata/">BridgeData V2</a> (CC BY 4.0), Walke et al., <a href="https://arxiv.org/abs/2308.12952">arXiv:2308.12952</a></sub>
</p>

## Run

Each project has its own README with setup and instructions. Every model call goes through the [VLM Run Gateway](https://www.vlm.run/gateway): get a key at [app.vlm.run](https://app.vlm.run/sign-in) and put it in `.env` here (`cp .env.example .env`). ffmpeg is required.

```bash
pip install -r requirements.txt   # or each project's environment.yml
```

## License

[Apache-2.0](LICENSE). Datasets keep their own licenses; each project's README names its source.
