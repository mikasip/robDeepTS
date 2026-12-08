# robDeepTS

`robDeepTS` provides robust deep learning for time series forecasting and
outlier detection. It offers LSTM, GRU and temporal convolutional network (TCN)
models with configurable robust scaling, Huber or Tukey loss, and iterative
Hampel cleaning. These options can also be disabled for a conventional
baseline. The model architectures are described by Hochreiter and Schmidhuber
(1997; <https://doi.org/10.1162/neco.1997.9.8.1735>), Cho et al. (2014;
<https://doi.org/10.3115/v1/W14-4012>), and Bai et al. (2018;
<https://doi.org/10.48550/arXiv.1803.01271>).

## Installation

Install R and the R package from GitHub:

```r
install.packages("remotes")
remotes::install_github("mikasip/robDeepTS")
```

This installs the R dependencies, including `keras3`, `tensorflow` and
`reticulate`, but does not itself install the Python packages. You need a
Python environment containing Python Keras, TensorFlow and NumPy as well.

### Recommended setup: a separate Python environment

On Windows, install 64-bit Python 3.12 and the
[Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
Then start a **fresh R session** and run the following once. This creates a
separate environment and installs its Python dependencies together:

```r
if (reticulate::virtualenv_exists("robdeepts"))
  stop("The robdeepts environment already exists; choose a new name.")
reticulate::virtualenv_create("robdeepts", version = "3.12", packages = NULL)
reticulate::py_install(c("numpy", "tensorflow", "keras", "scipy", "pandas",
                         "Pillow", "pydot", "ipython"),
                       envname = "robdeepts", method = "virtualenv", pip = TRUE)
```

In each fresh R session, select that environment **before** loading Python or
attaching `robDeepTS`:

```r
reticulate::use_virtualenv("robdeepts", required = TRUE)
library(robDeepTS)
reticulate::py_config()             # shows the Python and NumPy actually used
check_python_environment()          # rerun the import and TensorFlow check
```

These commands also work on macOS and Linux with Python 3.12 installed.
Explicit Python
selections, particularly `RETICULATE_PYTHON`, can override the environment
above; inspect `py_config()` and the
[reticulate discovery order](https://rstudio.github.io/reticulate/articles/versions.html#order-of-discovery).
The active Python cannot be changed after it has been initialized: restart R
before selecting another one. The Windows request for Python 3.10–3.12 is
only a hint for reticulate's managed environment; it does not repair or replace
an explicitly selected environment.

Alternatively, in a fresh R session, `Sys.setenv(RETICULATE_PYTHON = "managed")`
followed by `reticulate::py_require(python_version = "3.12")` and
`library(robDeepTS)` asks reticulate to resolve a managed environment. The
first use may download Python and Python packages. See the
[keras3 installation guide](https://keras3.posit.co/articles/getting_started.html)
for other installation options.

When attached interactively, robDeepTS initializes the selected Python and
checks NumPy, TensorFlow and the Keras backend. It warns if the check fails;
the first model fit also checks and stops on failure, including in
non-interactive sessions. Imports and the first model fit can take time.
The check cannot detect every possible runtime or hardware problem.

## Example

```r
library(robDeepTS)
set.seed(42)
x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
x[150] <- x[150] + 4
fit <- LSTM(x, lag = 10, loss = "huber", n_cleaning_steps = 2,
            n_epochs = 10, verbose = 1, seed = 42)
print(fit)
summary(fit)
predict(fit, steps_ahead = 5)
outliers <- detect_outliers(fit, threshold = 3, backcast = FALSE)
plot(fit, threshold = 3)
```

`detect_outliers()` compares one-step residuals with a multiple of their fitted
MAD scale; it is not a probability or a guaranteed false-positive rate. Training
data are used by default. Explicit `data` is treated as an independent series;
its observations are Hampel-cleaned before entering subsequent input windows.
Set `clean_history = FALSE` to use raw observations. When the model was fitted
without training backcasting, detection by default fits an additional
reversed-series model to backcast an initial history, so the first `lag`
observations can also be scored. This is a non-causal diagnostic and adds a
full model fit. Set `backcast = FALSE` in detection to skip it and leave those
observations unscored. Detection uses the forward fitted model's residual scale,
not a scale refitted on new data.

The paper-oriented LSTM and GRU defaults use two 64-unit layers, Huber
`delta = 2`, seven cleaning passes and 20 epochs per fit. Examples explicitly
reduce training settings to keep them short. Numeric vectors and univariate
`ts`, `zoo`, `xts`, and tsibble inputs are accepted; missing values must be
handled before fitting. Forecasts from `ts` training data are returned as
`ts` objects, and detection includes time indices for time-indexed input.

See the vignette for robust and non-robust configurations and simulated
forecasting and detection examples. The help pages for `LSTM`, `GRU`, and
`TCN` describe their architectures; `rob_nn` documents shared training and
robustness options and can also train a caller-supplied Keras model. This is an
early package version: interfaces may change, and neural-network forecasts
depend on model choices and training.

Package help and the namespace are generated from roxygen2 comments. After
editing them, run `roxygen2::roxygenise()` from the package directory.
