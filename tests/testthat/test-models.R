skip_without_tensorflow <- function() {
    skip_on_cran()
    tryCatch(tensorflow::tf_config(),
             error = function(e) skip(paste("TensorFlow unavailable:", conditionMessage(e))))
}

test_that("windows and validation reject malformed inputs", {
    w <- robDeepTS:::make_xy(1:8, 3, 2)
    expect_equal(dim(w$X), c(4, 3, 1))
    expect_equal(w$Y[1, ], c(4L, 5L))
    expect_error(LSTM(1:10, lag = 0), "lag")
    expect_error(LSTM(rep(1, 20), lag = 2, n_epochs = 1), "scale")
    expect_error(GRU(1:10, lag = 3, loss = "unknown"), "loss")
    expect_error(TCN(1:10, lag = 3, hidden_units = c(2, 0), dropouts = c(0, 0)), "hidden_units")
})

test_that("all architectures forecast and support separate detection", {
    skip_without_tensorflow()
    set.seed(51)
    series <- as.numeric(stats::arima.sim(list(ar = 0.6), n = 55))
    constructors <- list(LSTM, GRU, TCN)
    for (constructor in constructors) {
        model <- constructor(series, lag = 4, horizon = 2,
                             hidden_units = c(3, 2), dropouts = c(0, 0),
                             l1 = 0, l2 = 0, n_epochs = 1,
                             n_cleaning_steps = 0, verbose = 0, seed = 12)
        expect_s3_class(model, "robnn")
        expect_length(predict(model), 2)
        expect_length(predict(model, 5), 5)
        expect_true(all(is.finite(predict(model, 3, history = tail(series, 6)))))
        expect_error(predict(model, 0), "steps_ahead")
        train <- detect_outliers(model, 2, backcast = FALSE)
        fresh <- detect_outliers(model, 2, series, backcast = FALSE, clean_history = FALSE)
        expect_equal(names(train), c("index", "observation", "fitted", "residual",
                                     "standardized_residual", "outlier"))
        expect_true(all(is.na(train$outlier[1:4])))
        expect_equal(train$fitted, fresh$fitted, tolerance = 1e-5)
        expect_equal(train$standardized_residual, fresh$standardized_residual, tolerance = 1e-5)
        expect_equal(train$outlier[-(1:4)], abs(train$standardized_residual[-(1:4)]) > 2)
        edge <- detect_outliers(model, abs(train$standardized_residual[10]), backcast = FALSE)
        expect_false(edge$outlier[10])
        altered <- series
        altered[10] <- altered[10] + 20
        expect_equal(detect_outliers(model, 2, altered, backcast = FALSE, clean_history = FALSE)$fitted[10], fresh$fitted[10], tolerance = 1e-5)
        expect_error(detect_outliers(model, 0), "threshold")
        expect_error(detect_outliers(model, 2, 1:4), "data")
        expect_s3_class(summary(model), "summary.robnn")
    }
})

test_that("cleaning and robust losses operate with rolling scales", {
    skip_without_tensorflow()
    set.seed(91)
    series <- as.numeric(stats::arima.sim(list(ar = 0.5), n = 60))
    series[55] <- series[55] + 5
    for (loss in c("huber", "tukey_biweight")) {
        model <- LSTM(series, lag = 4, hidden_units = 3, dropouts = 0,
                      loss = loss, n_epochs = 1, n_cleaning_steps = 1,
                      cleaning_sliding_window = TRUE, cleaning_sliding_window_width = 9,
                      verbose = 0, seed = 11)
        expect_length(model$cleaned_data, length(series))
        expect_true(all(is.finite(predict(model, 3))))
        cleaned_tail <- tail(model$cleaned_data, model$lag) * model$scale_data + model$location_data
        expect_equal(predict(model, 3), predict(model, 3, history = cleaned_tail))
        scores <- detect_outliers(model, 2, backcast = FALSE)
        expect_equal(scores$standardized_residual[-(1:4)], model$scaled_resids)
        expect_equal(scores$observation, series)
        new <- detect_outliers(model, 2, series, backcast = FALSE)
        expect_equal(new$standardized_residual[-(1:4)],
                     new$residual[-(1:4)] / (model$resid_scale * model$scale_data))
        expect_equal(length(model$maes), 1)
    }
})

test_that("fixed tuning, validation and single-lag TCN work", {
    skip_without_tensorflow()
    set.seed(25)
    series <- as.numeric(stats::arima.sim(list(ar = 0.4), n = 55))
    model <- TCN(series[1:40], lag = 1, hidden_units = 2, dropouts = 0,
                 loss = "huber", recalculate_huber_delta = FALSE,
                 val_data = series[41:55], n_cleaning_steps = 1,
                 n_epochs = 1, verbose = 0, seed = 25)
    expect_true(is.finite(predict(model, 1)))
    expect_equal(model$backcast_args$val_data, rev(series[41:55]))
    expect_error(TCN(series, lag = 2, hidden_units = 2, dropouts = 0,
                     val_data = series, validation_split = 0.2),
                 "val_data or validation_split")
})

test_that("default TCN dropouts adapt to the number of blocks", {
    skip_without_tensorflow()
    set.seed(26)
    series <- as.numeric(stats::arima.sim(list(ar = 0.4), n = 40))
    model <- TCN(series, lag = 4, hidden_units = c(2, 2), n_cleaning_steps = 0,
                 n_epochs = 1, verbose = 0, seed = 26)
    expect_true(is.finite(predict(model, 1)))
})

test_that("early stopping uses the selected validation loss on every fit", {
    skip_without_tensorflow()
    monitors <- character()
    early_stopping <- get("callback_early_stopping", envir = asNamespace("robDeepTS"))
    local_mocked_bindings(
        callback_early_stopping = function(...) {
            callback <- early_stopping(...)
            monitors <<- c(monitors, callback$monitor)
            callback
        },
        .package = "robDeepTS"
    )
    set.seed(31)
    series <- as.numeric(stats::arima.sim(list(ar = 0.5), n = 70))
    for (loss in c("mse", "mae", "huber", "tukey_biweight")) {
        for (cleaning_steps in 0:1) {
            monitors <- character()
            model <- LSTM(series[1:50], lag = 3, hidden_units = 3, dropouts = 0,
                          l1 = 0, l2 = 0, loss = loss, val_data = series[51:70],
                          n_epochs = 3, n_cleaning_steps = cleaning_steps,
                          verbose = 0, seed = 9)
            expect_equal(monitors, rep("val_loss", cleaning_steps + 1L))
            validation <- (series[51:70] - model$location_data) / model$scale_data
            windows <- robDeepTS:::make_xy(validation, 3, 1)
            evaluation <- keras3::evaluate(model$model, windows$X, windows$Y, verbose = 0)
            expect_equal(as.numeric(evaluation$loss), min(model$history$metrics$val_loss),
                         tolerance = 1e-5)
        }
    }
    monitors <- character()
    LSTM(series, lag = 3, hidden_units = 3, dropouts = 0, loss = "mae",
         validation_split = 0.2, n_epochs = 1, n_cleaning_steps = 1,
         verbose = 0, seed = 9)
    expect_equal(monitors, c("val_loss", "val_loss"))
})

test_that("the shared trainer is exported and accepts a custom architecture", {
    expect_true("rob_nn" %in% getNamespaceExports("robDeepTS"))
    expect_error(rob_nn(1:10, function(lag, horizon) NULL, lag = 0), "lag")
    skip_without_tensorflow()
    constructor <- function(lag, horizon) {
        input <- keras3::layer_input(shape = c(lag, 1L))
        output <- keras3::layer_flatten(input)
        output <- keras3::layer_dense(output, units = horizon)
        keras3::keras_model(input, output)
    }
    set.seed(71)
    series <- as.numeric(stats::arima.sim(list(ar = 0.5), n = 55))
    model <- rob_nn(series, constructor, lag = 4, horizon = 2,
                    loss = "huber", n_cleaning_steps = 1,
                    n_epochs = 1, verbose = 0, seed = 71)
    expect_s3_class(model, "robnn")
    expect_length(predict(model, 3), 3)
    expect_length(detect_outliers(model, 2, backcast = FALSE)$outlier, length(series))
})

test_that("univariate input validation preserves time and reports missing values", {
    x <- ts(1:10, start = c(2020, 3), frequency = 12)
    parsed <- robDeepTS:::extract_series(x, "data", 4)
    expect_equal(parsed$values, as.numeric(x))
    expect_equal(parsed$time, as.numeric(time(x)))
    expect_equal(parsed$tsp, tsp(x))
    expect_error(robDeepTS:::extract_series(c(1, NA, 3), "data", 2), "missing values")
    expect_error(robDeepTS:::extract_series(c(1, Inf, 3), "data", 2), "non-finite")
    z <- zoo::zoo(1:10, as.Date("2020-01-01") + 0:9)
    expect_equal(robDeepTS:::extract_series(z, "data", 2)$time, zoo::index(z))
    skip_if_not_installed("xts")
    xt <- xts::xts(1:10, order.by = zoo::index(z))
    expect_equal(robDeepTS:::extract_series(xt, "data", 2)$values, as.numeric(xt))
    expect_error(robDeepTS:::extract_series(cbind(xt, xt), "data", 2), "one value column")
})

test_that("tsibble input must be a single numeric series", {
    skip_if_not_installed("tsibble")
    x <- tsibble::as_tsibble(data.frame(time = as.Date("2020-01-01") + 0:9, value = 1:10),
                             index = time)
    parsed <- robDeepTS:::extract_series(x, "data", 2)
    expect_equal(parsed$values, as.numeric(1:10))
    expect_equal(parsed$time, x$time)
    keyed <- tsibble::as_tsibble(data.frame(time = rep(as.Date("2020-01-01") + 0:4, 2),
                                           zone = rep(c("a", "b"), each = 5),
                                           value = 1:10), key = zone, index = time)
    expect_error(robDeepTS:::extract_series(keyed, "data", 2), "only one tsibble key")
    one_key <- keyed[keyed$zone == "a", ]
    expect_equal(robDeepTS:::extract_series(one_key, "data", 2)$values, as.numeric(1:5))
    multivariate <- tsibble::as_tsibble(data.frame(time = x$time, x = 1:10, y = 11:20),
                                       index = time)
    expect_error(robDeepTS:::extract_series(multivariate, "data", 2), "exactly one numeric")
    x$value[3] <- NA
    expect_error(robDeepTS:::extract_series(x, "data", 2), "missing values")
})

test_that("backcasting and causal new-data cleaning work with fitted models", {
    skip_without_tensorflow()
    set.seed(42)
    x <- ts(as.numeric(stats::arima.sim(list(ar = 0.6), n = 55)),
            start = c(2020, 1), frequency = 12)
    model <- LSTM(x, lag = 4, hidden_units = 3, dropouts = 0, l1 = 0, l2 = 0,
                  n_epochs = 1, n_cleaning_steps = 0, verbose = 0, seed = 12)
    p <- predict(model, 3)
    expect_s3_class(p, "ts")
    expect_equal(as.numeric(time(p)[1]), as.numeric(tail(time(x), 1)) + 1 / 12)
    p2 <- predict(model, 3, history = tail(x, 10))
    expect_s3_class(p2, "ts")
    expect_equal(as.numeric(time(p2)[1]), as.numeric(tail(time(x), 1)) + 1 / 12)
    expect_false(is.ts(predict(model, 3, history = as.numeric(tail(x, 10)))))
    train <- detect_outliers(model, 2, backcast = TRUE)
    expect_equal(train$time, as.numeric(time(x)))
    expect_true(all(is.finite(train$fitted)))
    expect_true(all(is.finite(train$standardized_residual)))
    fresh <- as.numeric(x)
    baseline <- detect_outliers(model, 2, fresh, backcast = FALSE, clean_history = TRUE)
    fresh[10] <- fresh[10] + 1000
    clean <- detect_outliers(model, 2, fresh, backcast = FALSE, clean_history = TRUE)
    raw <- detect_outliers(model, 2, fresh, backcast = FALSE, clean_history = FALSE)
    expect_equal(clean$fitted[10], baseline$fitted[10], tolerance = 1e-5)
    expect_true(any(abs(clean$fitted[11:14] - raw$fitted[11:14]) > 1e-5))
    expect_true(all(is.na(clean$fitted[1:4])))
    fresh_scores <- detect_outliers(model, 2, x, backcast = TRUE)
    expect_equal(fresh_scores$time, as.numeric(time(x)))
    expect_true(all(is.finite(fresh_scores$fitted)))
    expect_equal(clean$fitted[1:10], baseline$fitted[1:10], tolerance = 1e-5)
    old_model <- model
    old_model$backcast_args <- NULL
    expect_error(detect_outliers(old_model, 2), "refit it or use backcast = FALSE")
    expect_length(detect_outliers(old_model, 2, backcast = FALSE)$outlier, length(x))
})

test_that("training backcasting matches the explicit extended-series workflow", {
    skip_without_tensorflow()
    set.seed(64)
    x <- ts(as.numeric(stats::arima.sim(list(ar = 0.6), n = 55)),
            start = c(2020, 1), frequency = 12)
    values <- as.numeric(x)
    values[2] <- values[2] + 8
    x[] <- values
    args <- list(lag = 4, horizon = 2, hidden_units = 3, dropouts = 0,
                 l1 = 0, l2 = 0, n_epochs = 1, n_cleaning_steps = 1,
                 val_data = values[1:15], verbose = 0, seed = 12)

    reverse_fit <- do.call(LSTM, c(list(data = rev(values)), args))
    prefix <- rev(as.numeric(predict(reverse_fit, steps_ahead = args$lag)))
    manual <- do.call(LSTM, c(list(data = c(prefix, values)), args))
    manual_scores <- detect_outliers(manual, 2, backcast = FALSE)
    fit <- do.call(LSTM, c(list(data = x, backcast = TRUE), args))

    expect_equal(fit$backcast_history, prefix, tolerance = 1e-5)
    expect_equal(fit$original_data, values)
    expect_equal(fit$cleaned_data, manual$cleaned_data[-seq_len(args$lag)], tolerance = 1e-5)
    expect_equal(fit$scaled_resids, manual_scores$standardized_residual[-seq_len(args$lag)], tolerance = 1e-5)
    expect_equal(fit$fitted_values, manual_scores$fitted[-seq_len(args$lag)], tolerance = 1e-5)
    expect_equal(as.numeric(predict(fit, 3)), predict(manual, 3), tolerance = 1e-5)
    expect_equal(as.numeric(time(predict(fit, 1))), as.numeric(tail(time(x), 1)) + 1 / 12)

    fit$backcast_args <- NULL
    scores <- detect_outliers(fit, 2)
    expect_equal(scores$index, seq_along(values))
    expect_equal(scores$time, as.numeric(time(x)))
    expect_equal(scores$standardized_residual, fit$scaled_resids)
    expect_equal(scores, detect_outliers(fit, 2, backcast = FALSE))
    expect_true(all(is.finite(scores$standardized_residual)))
    expect_equal(summary(fit)$n, length(values))
})

test_that("training backcasting validates its flag and permits disabled cleaning", {
    expect_error(LSTM(1:10, lag = 2, backcast = NA), "backcast")
    skip_without_tensorflow()
    set.seed(65)
    x <- as.numeric(stats::arima.sim(list(ar = 0.5), n = 30))
    fit <- GRU(x, lag = 3, hidden_units = 2, dropouts = 0,
               n_epochs = 1, n_cleaning_steps = 0, verbose = 0,
               seed = 65, backcast = TRUE)
    expect_null(fit$cleaned_data)
    expect_length(fit$scaled_resids, length(x))
    expect_true(all(is.finite(detect_outliers(fit, 2)$standardized_residual)))
})

test_that("cleaning refits restart Adam at lr_end for every loss", {
    skip_without_tensorflow()
    set.seed(98)
    series <- as.numeric(stats::arima.sim(list(ar = 0.4), n = 40))
    for (loss in c("mse", "mae", "huber", "tukey_biweight")) {
        model <- LSTM(series, lag = 3, hidden_units = 2, dropouts = 0,
                      loss = loss, n_epochs = 1, n_cleaning_steps = 1,
                      recalculate_huber_delta = FALSE, clear_weights_at_cleaning = TRUE,
                      lr_end = 0.0003, verbose = 0, seed = 98)
        lr <- as.numeric(model$model$optimizer$learning_rate$numpy())
        expect_lt(abs(lr - 0.0003), 1e-9)
    }
})
