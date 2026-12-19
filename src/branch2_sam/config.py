"""Constants shared by every module of the Branch 2 pipeline."""

DATASET = "Rajarshi-Roy-research/Defactify_Image_Dataset"
MODEL = "facebook/sam2.1-hiera-tiny"  # if this id is not found, try "facebook/sam2-hiera-tiny"
MODES = ("rgb", "residual")  # the two inputs fed to SAM 2
VARIANTS = MODES + ("both",)  # what the classifier head can be trained on
GRID = 4  # every FPN level is average-pooled to GRID x GRID cells
CHANNELS = 256  # SAM 2 FPN channels; mean+std of them gives 512 numbers per token
