skip_without_tensorflow <- function() {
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

test_that("all architectures forecast and support independent detection", {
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
        train <- detect_outliers(model, 2)
        fresh <- detect_outliers(model, 2, series)
        expect_equal(names(train), c("index", "observation", "fitted", "residual",
                                     "standardized_residual", "outlier"))
        expect_true(all(is.na(train$outlier[1:4])))
        expect_equal(train$fitted, fresh$fitted, tolerance = 1e-5)
        expect_equal(train$standardized_residual, fresh$standardized_residual, tolerance = 1e-5)
        expect_equal(train$outlier[-(1:4)], abs(train$standardized_residual[-(1:4)]) > 2)
        edge <- detect_outliers(model, abs(train$standardized_residual[10]))
        expect_false(edge$outlier[10])
        altered <- series
        altered[10] <- altered[10] + 20
        expect_equal(detect_outliers(model, 2, altered)$fitted[10], fresh$fitted[10], tolerance = 1e-5)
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
        scores <- detect_outliers(model, 2)
        expect_equal(scores$standardized_residual[-(1:4)], model$scaled_resids)
        expect_equal(scores$observation, series)
        new <- detect_outliers(model, 2, series)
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
    expect_error(TCN(series, lag = 2, hidden_units = 2, dropouts = 0,
                     val_data = series, validation_split = 0.2),
                 "val_data or validation_split")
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
    expect_length(detect_outliers(model, 2)$outlier, length(series))
})
