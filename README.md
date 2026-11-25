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

The package requires R, the R packages `keras3` and `tensorflow`, and a working
TensorFlow Python environment. Follow the
[keras3 installation instructions](https://keras3.posit.co/articles/getting_started.html)
to configure the backend. From the parent directory of this repository:

```r
install.packages("robDeepTS", repos = NULL, type = "source")
```

On Windows, before Python is initialized, the package requests Python 3.10
through 3.12 from reticulate to avoid incompatible NumPy requirements in
some TensorFlow and keras3 combinations. This does not replace an explicitly
selected or already initialized Python environment. If it is incompatible,
restart R and call `reticulate::py_require(python_version = "3.12")` before
loading the package, or select a compatible environment explicitly.

```r
library(robDeepTS)
set.seed(42)
x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
x[150] <- x[150] + 4
fit <- LSTM(x, lag = 10, loss = "huber", n_cleaning_steps = 2,
            n_epochs = 10, verbose = 0, seed = 42)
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
