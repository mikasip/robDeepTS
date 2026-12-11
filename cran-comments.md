## Submission

This is a new submission.

## R CMD check results

0 errors | 0 warnings | 1 note

* NOTE: "New submission"

## Notes for the reviewers

* The package interfaces with Python through 'reticulate' and 'keras3'
  and requires a Python installation with NumPy, TensorFlow and Keras
  (see SystemRequirements). Package loading does not require Python.
  Tests that fit neural networks are skipped on CRAN and when TensorFlow
  is unavailable.
* Examples in the Rd files are wrapped in \dontrun{} because they train
  neural networks and need a working TensorFlow installation.
* The vignette is pre-built (precomputed outputs from vignettes/robDeepTS.Rmd.orig),
  for the same reason: it does not run TensorFlow when the package is checked.