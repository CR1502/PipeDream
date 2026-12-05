# Notes

- Step 1 (train_vae.py, models/vae_model.py): code still needs a Codex review (gpt-6.2-astra). Codex CLI was not available in the environment when the step was implemented.
- Step 1: episode data was found at data/data/episodes and moved to data/episodes to match the spec.
- Step 1: at the user's request, NUM_EPOCHS in train_vae.py was raised from the spec's 20 to 50 (resumed from the epoch-20 checkpoint).
- Step 1 experiment: KL_WEIGHT lowered from the spec's 1.0 to 0.5 to improve bird reconstruction. KL=1.0 results kept as models/vae_kl1.0.pth, models/vae_checkpoint_kl1.0.pth, outputs/vae_reconstructions_kl1.0.png.
