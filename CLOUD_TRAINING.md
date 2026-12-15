# Cloud training without laptop downloads

The original architecture and four training phases are unchanged. This is research software, not a clinical diagnostic system.

## Start with X-ray (no local dataset download)

1. Open [Kaggle Notebooks](https://www.kaggle.com/code), import `notebooks/Cloud_Training.ipynb`, enable an NVIDIA GPU and internet, and add the [NIH Chest X-rays dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data) as an input. Kaggle mounts it read-only.
2. Run the setup cells and X-ray section only. If Kaggle uses a different mount name, update the NIH path. Keep the notebook private. Persist results by saving a private notebook version or using approved private storage.
3. Alternatively, open the notebook in Google Colab and mount private cloud storage with authorized extracted data. This also avoids downloading onto the laptop.

## Other modalities

- [EchoNet-Dynamic](https://echonet.github.io/dynamic/) requires individual research access. Do not upload restricted data to public notebook datasets or share private access URLs. Use permitted private cloud storage only.
- [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) provides labeled MRI data. Obtain the official training dataset and follow its usage terms.
- Training cannot be performed on either dataset without the actual authorized data. The runner fails when data or a usable CUDA GPU is absent.
- Use the same cloud run and source revision for all four phases, with the X-ray, Echo and MRI datasets in place. To run one phase, use `python scripts/cloud_train.py --stage xray` (replace xray with echo, mri or fusion). For all phases use `--stage all`. The notebook links the configured raw directories and keeps outputs separate from the old tracked metrics.

## Controls

The runner checks data layout, train/validation/test patient overlap, path integrity, artifact hashes and held-out prediction counts. It forces fresh fusion embeddings, checks that the complete test splits were evaluated, and writes per-stage artifact manifests. It deliberately does not run quick-test jobs in the production checkpoint directories. Each completed encoder is required before fusion; resume interrupted encoder training with `--resume` only if its split index, last checkpoint and matching source/data remain unchanged. Fusion does not provide resume; preserve incomplete artifacts and restart in a fresh run as needed.

The existing fusion evaluation CSV compares against historical standalone reference numbers from the README; those are not newly measured baselines. Always consult the fresh standalone predictions and metrics. Training three separate cohorts cannot validate true paired multimodal inference. Clinical deployment requires independent validation.

Original checkpoints and weights are not supplied by this change. No model training or GPU validation is claimed by adding the notebook. Do not publish research weights without checking dataset/model redistribution terms.
