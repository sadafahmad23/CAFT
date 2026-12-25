# Data versions and checksums

CogBeacon: https://github.com/MikeMpapa/CogBeacon-MultiModal_Dataset_for_Cognitive_Fatigue, commit
cc6d8713d431ca6f45816a273a03a84ae4153938. SHA-256 of the archives in that commit:

```
14951f86c0e9d302ab7d322ad8f5f6a03cfb9b994d6635f2790718a82a40f4a1  eeg.tar.xz
9d620cfc88501b8361b37f88821a73107d463c197f6355c081530a7a71a244aa  face_keypoints.tar.xz
95fa83de1a3e96f82b31c8ee43cb3d1fefde42ac4a5f43ae365aecbe01e8eb78  fatigue_self_report.tar.xz
46733c9879c88ebd75a47a1024e6260b4a105f72125ce17fbf48d30d389bce13  user_performance.tar.xz
```

Extract the four archives into one folder and pass it to `run_numpy.sh` / `data_pipeline.py --root`. The pipeline gives
6,972 rounds in 77 sessions of 20 participants; `results/final/design.csv` is the matched design built from it.

UNIVERSE: https://doi.org/10.5281/zenodo.10371068 (Anders et al., Sci. Data 2024); verify the archives against the checksums
listed on the Zenodo record. FatigueSet: https://www.esense.io/datasets/fatigueset.
