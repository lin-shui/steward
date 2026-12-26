# Three-role RSI on LIBERO-Spatial

English | [中文](README.zh.md)

This experiment records 42 rounds on a 910C worker. Round 41 stopped during a service outage, leaving 41 scored candidates. Round 42 advanced the shared ref of a separate experimental Git repository. The upstream default Ego, multi-embodiment RSI, world state and benchmark judges remain unchanged.

## Recover the approved code

Run these commands from a full checkout containing the initial Universal Ego implementation. Use Git and Python 3.11 or newer. Offline extraction uses the standard library and the repository. The tests and controller also use jsonschema 4.

```sh
D=steward/rsi/experiments/libero_spatial
python "$D/ledger.py" .artifacts/rsi42
python -m pip install 'jsonschema>=4.18,<5'
python -m unittest discover -s "$D" -v
```

Choose an output directory that does not exist. The extractor reads the original blobs from Git, applies the [zero-context patch](promotion.patch) in a temporary directory, checks the existing RSI static policy, compiles each module and verifies both SHA-256 digests. It only exports files. Applying this patch to today's default Ego would mix incompatible revisions.

The [promotion record](promotion.json) identifies the experimental shared, parent and approved commits, module digests and review artifacts. Timestamps cover preflight completion, final request, approval, decision and finish in that order. The digests support comparison with the archived evidence. They cannot independently establish simulation results.

## Promotion protocol

1. **Evolver** reads public training observations, its parent and inherited public checks. It proposes unique text replacements in two Ego modules. A single-round `--proposal` JSON can specify `parent`, `diagnosis` and `edits` with `file`, `old` and `new`.
2. **Verifier** independently sees the full candidate and its diff against shared. It requests one to three public probes. The controller combines inherited checks by task, initial state and oracle. Both preflight and the upstream static gate precede candidate execution.
3. **Explorer** operates the simulator via the isolated worker. The controller checks loaded source digests, network isolation, the separate official result pipe and completed actions. Each shared revision and environment uses one control per case. Training requires 5/5, at least one gain, no losses and no failed probes.
4. Only the candidate repeats its gains. All must succeed before the held-out panel runs. Require 5/5 held out with no regression. Keep inconclusive probes for final review. Endpoint finger contact alone cannot veto. Only an explicit independent approval with unchanged candidate sources and an unchanged shared ref can advance that ref atomically and stop the run.

## Worker requirements

The fixed-control controller and 910C episode adapter assume a provisioned Linux worker, network namespaces, authenticated Codex CLI, DeepSeek access, two live SAM3 services, LIBERO and the official judge. The worker contains `base/steward` and `driver/episode_driver_netns_v2.py`. Its parent supplies `config` (proxy, perception, Ego bootstrap, isolated root and profile), `ports`, `runtime`, `bin` and `run.sh`. Lanes use logical devices 4 and 6. Set `STEWARD_RSI_JAIL_PREFIX` for the driver jail prefix. Deployment assets, credentials and private trajectories are excluded.

```sh
python "$D/campaign.py" --worker "$WORKER" --workspace "$RUNS" --environment "$PROFILE_ID" --rounds 3
```

Use an exclusive worker and a fresh ledger. Keep the environment fingerprint stable until the model, driver or simulator configuration changes. Controls are recorded on demand. Damaged receipts stop the experiment. To continue a retained candidate, pass its `decision.json` from this workspace to `--continue-from`. Inspect processes before clearing a stale worker lock. Keep workspaces private because they contain prompts and receipts. The historical campaign used forwarded model calls, previously frozen controls and additional independent physics replays. This implementation invokes Codex directly and collects controls in a fresh workspace. The historical campaign was not rerun on this integration.

## Read the results

The [round table](rounds.csv) tracks a black bowl between a plate and a ramekin, next to a ramekin, at table center, on a cookie box and inside the top drawer, respectively. Each T0–T4 cell shows public starts 0, 2 and 3 in order. Y means official success, N means failure and a dash means untested. Training start 0 is included in the public score. Only totals are published for held-out start 1. Round 41 was invalid. Probe counts are raw through round 21 and deduplicated from round 22. Round 35 reused training controls. From round 36 all shared controls were frozen. Earlier shared resampling could erase a measured gain despite a successful candidate repeat.

Round 42 associated a narrow observation with a unique overlapping vessel and retried a whole-dish query within budget only when all supplementary masks were edges. The fixed control and candidate scored 2/5 and 5/5 in training and 3/5 and 5/5 held out. The candidate scored 15/15 publicly and repeated T0, T2 and T4 successfully. Of 39 probes, 23 passed and none failed. Nine lacked a baseline success to preserve and seven lacked a placement claim to check. These recurring starts do not establish long-run success on other tasks or real hardware.
