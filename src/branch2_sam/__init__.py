"""Branch 2 of the Multi-Branch AI-Generated Image Detector: SAM 2 boundary tokens.

Modules
    config     constants (dataset, model id, input modes)
    data       Defactify access, splits, perturbations, preprocessing
    encoder    frozen SAM 2 image encoder, Laplacian residual, token pooling
    features   feature extraction + on-disk cache
    head       trainable projection/classifier on cached features, metrics
    tokens     BoundaryTokenGenerator: image -> (B, 96, 512) tokens
    run        extract features + train + evaluate one experiment
    evaluate   final tables: seeds, leave-one-generator-out, token export
    figures    ROC / confusion / per-generator / example figures
    visualize  SAM 2 segmentation figure + per-image feature vectors
    indices    which dataset rows were used (for aligning with other branches)

Run any of them with:  python -m src.branch2_sam.<module> --help
"""
