# Model weights

Full-pipeline runs save compatible CNN weights under `results/<dataset>/`.
Weights are excluded from Git because they are binary generated artifacts.
The app loads them only when the user explicitly requests it.
