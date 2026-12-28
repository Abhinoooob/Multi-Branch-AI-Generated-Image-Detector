# 20 things to fix, most damaging first

"Report" is the August 2026 mid-term report. Numbers come from the report, `docs/branch2/RESULTS.md` or the code.

## Results are not valid until these are fixed

1. **The fused system has no result.** Each branch was only measured alone. The project's main claim is untested.
   *Fix:* run the three commands in the README.
2. **The MST saw the real test photos.** It was trained on 163,957 COCO 2017 images. That is the whole dataset
   (118,287 train + 5,000 val + 40,670 test). Defactify's real photos come from COCO. The MST may therefore recognise real test
   images it has already seen. *Fix:* retrain without the COCO images used in Defactify, or test on real photos
   from another source.
3. **Image size gives the answer away.** Width and height alone reach AUROC 0.994 on Defactify.
   *Fix:* the shared recipe in `src/fusion/extract.py`, and always report the size-only score beside yours.
4. **Only real images get strong augmentation.** `clip_branch.py` adds about 28,000 solarised, equalised or
   colour-shifted copies of real photos and none of AI images. "Looks edited" then means "real".
   *Fix:* use `--no-balance` with a balanced sampler, or augment both classes the same way.
5. **The branches use different datasets.** CLIP and SAM 2 use Defactify, the MST uses COCO, and the DCT branch and the
   MST threshold use ArtiFact. *Fix:* one shared set of rows (done in `extract.py`), then retrain the DCT branch on it.
6. **The branches see different versions of an image.** CLIP crops at 224, SAM 2 at 384 with JPEG, DCT takes 256 native
   pixels, and the MST squashes the image to 256x256, which distorts it. *Fix:* same recipe first, as in `extract.py`.
7. **The proposed fusion can hardly use the CLIP branch.** CLIP is only the query, so its content never reaches the
   classifier. In a wiring test it scored 0.58, close to guessing. See `docs/FUSION.md`. *Fix:* the residual connection in `RECOMMENDED`.
8. **The CIFAKE result contradicts itself.** Both class means lie above the threshold, yet 94 of 100 real images are
   called AI. *Fix:* rerun with the frozen threshold.

## These hold back the benchmark score

9. **CLIP alone already reports 99.5%.** Fusion cannot show a gain on that test. *Fix:* make unseen generators and degraded images
   the headline.
10. **The dataset is too easy.** SAM 2 with random weights reaches AUROC 0.85 to 0.89. *Fix:* add a harder, aligned
    dataset such as the DDA training set.
11. **The MST score is weak and points the wrong way.** AUROC is 0.684, and AI images reconstruct better than real ones,
    against the theory in the report. *Fix:* feed its features to the fusion model instead of thresholding the raw error.
12. **Blur and resizing break the boundary branch.** AUROC falls from 0.97 to about 0.83. *Fix:* train on clean and
    degraded copies of each image together.
13. **Lighting is untested.** *Fix:* exposure, gamma, side light, low light with noise, at fixed levels.
14. **The promised benchmarks were not run.** The abstract says the system is evaluated on GenImage, Chameleon and
    RRBench. *Fix:* run them or change the abstract. In Chameleon, image width gives away the label, so crop and re-encode first.
15. **The generators are ageing.** The newest in training are SD 3, DALL-E 3 and Midjourney v6. FLUX is in the scope
    but not in the data. *Fix:* add FLUX and at least one 2026 generator, test only.
16. **All real photos come from COCO.** Phone, night and HDR photos are missing, and they cause false alarms.
    *Fix:* add a real-only test set and report the false-alarm rate.

## Reviewers will reject on these

17. **Tests are small and mostly run once.** The MST was tested on 200 images, and SAM 2's robustness has one seed.
    *Fix:* at least 2,000 test images, 5 seeds, confidence intervals, and thresholds chosen on validation only.
18. **No strong baselines.** *Fix:* a linear probe on DINOv3 or Perception Encoder, plus DDA and B-Free, on your exact
    test images. If a linear probe wins, the three branches need a different justification.
19. **The new idea is unclear.** CLIP plus frequency fusion is already published (AIDE, FGINet). The boundary idea is
    also not supported yet: the residual input was no better than plain RGB. *Fix:* claim one narrow thing. A controlled
    lighting-robustness study is the most open topic found so far.
20. **Nobody else can reproduce it.** The MST **training** code is in no repository, no checkpoint is published, the MST
    scripts crashed on import, two branches pinned different `transformers` versions, and there is no licence.
    *Fix:* add the MST training code first. The import crash and the version clash are fixed in this repository.
