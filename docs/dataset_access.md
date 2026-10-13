# Dataset Access

This study evaluates deepfake detection using two existing third-party datasets. Neither dataset was created or is owned by this project. No source videos or extracted face crops are redistributed here.

## FaceForensics++ (FF++)

- Official repository and current access instructions: https://github.com/ondyari/FaceForensics
- Original citation: Rössler et al. (2019), *FaceForensics++: Learning to Detect Manipulated Facial Images*.
- Obtain the dataset through the original providers and comply with their access conditions and terms of use.
- Evaluated content: original videos and Deepfakes, Face2Face, FaceSwap, and NeuralTextures manipulations, under c23 and c40 compression.
- Official source-level partition used in the study: 720 training, 140 validation, and 140 testing source videos.

## Celeb-DF v2

- Original project repository and access guidance: https://github.com/yuezunli/celeb-deepfakeforensics
- Original citation: Li et al. (2020), *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*.
- Obtain the dataset through the provider's current authorized procedure and respect its usage conditions.
- Official test set used here: 518 videos, comprising 178 real and 340 fake videos.
- This dataset was used **only for external evaluation**: no training, fine-tuning, checkpoint selection, or dataset-specific threshold adjustment.
- Original/native video encodings were used; effective face-resolution changes were simulated on extracted crops rather than introducing additional external video compression.

## Reproducing the experiments

Researchers must acquire authorized copies independently and use the providers' applicable terms. The public source code expects locally generated manifests and preprocessed face crops, but these restricted or identifying artifacts are not included in this repository. Reproduction of the complete training and evaluation workflow requires dataset access, compute resources, the documented preprocessing workflow, and environment setup.

This repository does not distribute raw videos, extracted face images, private access information, local dataset manifests, trained checkpoint binaries, or individual video predictions. The exact procedures and published aggregate-only evidence are documented elsewhere in this repository as the release is assembled.

**Do not commit downloaded videos, extracted faces, manifests containing private video paths, access links with credentials, or checkpoint binaries.**
