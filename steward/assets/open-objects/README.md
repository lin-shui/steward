# Open kitchen objects

English | [中文](README.zh.md)

High-detail kitchen objects from LIBERO and RoboCasa in their source MJCF layout: textured visual meshes and source collision decompositions. [import.sh](import.sh) imports the ten objects below into a data root with `steward import-mjcf`; from `steward/`, run `sh assets/open-objects/import.sh var/steward` after `build-kitchen`. Import copies the files, so the library does not depend on this directory afterwards.

| Asset name | Source | Category | Collision |
|---|---|---|---|
| `libero-white-bowl` | `libero/stable_scanned_objects/white_bowl` | bowl | 36 boxes |
| `libero-akita-black-bowl` | `libero/stable_scanned_objects/akita_black_bowl` | bowl | 40 boxes |
| `libero-plate` | `libero/stable_scanned_objects/plate` | plate | 10 boxes |
| `libero-porcelain-mug` | `libero/turbosquid_objects/porcelain_mug` | mug | 22 boxes |
| `libero-wooden-tray` | `libero/turbosquid_objects/wooden_tray` | tray | 15 boxes |
| `robocasa-kettle` | `robocasa/lightwheel/kettle/Kettle003` | kettle | 18 meshes |
| `robocasa-pot` | `robocasa/lightwheel/pot/Pot064` | pot | 40 meshes |
| `robocasa-tray` | `robocasa/lightwheel/tray/Tray002` | tray | 28 meshes |
| `robocasa-tupperware` | `robocasa/lightwheel/tupperware/Tupperware027` | box | 26 meshes |
| `robocasa-basket` | `robocasa/lightwheel/basket/Basket026` | basket | 29 meshes |

Masses and affordances are set in [import.sh](import.sh); they are estimates, not source data.

`robocasa/archives/` holds the complete RoboCasa object archives (`lightwheel.zip`, `sketchfab.zip`, `objaverse.zip`, about 2.3 GB, over 1,200 objects). They are ignored by git; `python scripts/download_open_assets.py --skip-libero` downloads them again through `HF_ENDPOINT` (default `https://hf-mirror.com`), and `--extract-robocasa` unzips them into `robocasa/<archive>/`. Import each further object's `model.xml` with `import-mjcf`. Some archive objects use features the importer rejects, such as Euler orientations or joints.

## License

All files are CC BY 4.0. Keep this attribution with any redistributed or derived asset:

- LIBERO assets: [lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets), from LIBERO (Liu et al., 2023), including Google Scanned Objects and TurboSquid models.
- RoboCasa assets: [RoboCasa](https://robocasa.ai) (Nasiriany et al., 2024), downloaded from the [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets) mirror.
