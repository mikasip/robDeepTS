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
outliers <- detect_outliers(fit, threshold = 3)
plot(fit, threshold = 3)
```

`detect_outliers()` compares one-step residuals with a multiple of their fitted
MAD scale; it is not a probability or a guaranteed false-positive rate. Training
data are used by default. Explicit `data` is treated as an independent series:
its first `lag` observations provide history and cannot be scored. Detection
uses the fitted model's residual scale, not a scale refitted on new data.

See the vignette for robust and non-robust configurations and simulated
forecasting and detection examples. The help pages for `LSTM`, `GRU`, and
`TCN` describe their architectures; `rob_nn` documents shared training and
robustness options and can also train a caller-supplied Keras model. This is an
early package version: interfaces may change, and neural-network forecasts
depend on model choices and training.

Package help and the namespace are generated from roxygen2 comments. After
editing them, run `roxygen2::roxygenise()` from the package directory.
