#' Train a neural forecasting model with optional robustness
#'
#' Fit an architecture supplied by the caller using sliding windows, with
#' configurable scaling, loss, and iterative residual-based cleaning. [LSTM()],
#' [GRU()], and [TCN()] construct networks and pass their shared training
#' arguments to this function.
#'
#' The robustification methodology follows
#' \insertCite{Sipila2026;textual}{robDeepTS}, where it is described and
#' evaluated for LSTM, GRU, and TCN networks.
#'
#' The robustness options are intended to reduce the influence of unusual
#' observations on a fitted forecasting model. Robust scaling puts the series
#' on a scale based on its median and median absolute deviation (MAD), while a
#' robust loss can reduce the contribution of large forecast errors. Optional
#' iterative cleaning follows the idea of
#' \insertCite{Gelper2010;textual}{robDeepTS}: observations with an
#' implausibly large scaled one-step prediction error are pulled back towards
#' their predicted values using a Hampel function
#' \insertCite{Hampel1986,redescending_m_estimators}{robDeepTS}, which limits
#' or removes the residual contribution of extreme observations. The model is
#' then refitted to the adjusted series. Together, these steps can make fitting
#' less sensitive to outliers; they do not identify every outlier or guarantee
#' improved forecasts, and genuine abrupt changes can also be downweighted.
#' The `"mse"` loss is a conventional, non-robust squared-error option;
#' `"mae"` uses absolute error, `"huber"` transitions from squared to absolute
#' error \insertCite{Huber1964}{robDeepTS}, and `"tukey_biweight"`
#' \insertCite{BeatonTukey1974}{robDeepTS} bounds the contribution of
#' sufficiently large errors.
#'
#' Training windows contain `lag` past values and the following `horizon`
#' targets. The selected model architecture maps each window to the future
#' target block. Scaling is estimated once from the original training series
#' and also applied to validation data. The initial model is optimized with
#' Adam using the selected loss. If validation data are supplied, training
#' stops early based on the selected validation loss and restores the best weights.
#'
#' When `n_cleaning_steps` is positive, each cleaning pass uses the current
#' model to predict one step ahead across the series, compares predictions
#' with the original observations, and scales residuals by their MAD around
#' zero. A Hampel function modifies the scaled residuals; those adjusted
#' residuals are added back to the predictions to form a cleaned series. The
#' first `lag` training observations remain unchanged. With training
#' backcasting, these are the synthetic prefix, not the original
#' observations. The model is then refitted on windows from this adjusted
#' series. Cleaning therefore changes both inputs and targets and is not simply
#' an outlier-flagging operation.
#'
#' The redescending Hampel function clips residual magnitudes between `k1` and
#' `k2`, decreases their contribution to zero between `k2` and `k3`, and
#' replaces residuals at or beyond `k3` with zero. When redescending is
#' disabled, residuals are clipped at `k1` instead. A centered rolling MAD can
#' be used in place of a global MAD, with endpoint scales extended. Cleaning
#' and training diagnostics are in-sample, and rolling scales use observations
#' on both sides of a residual.
#'
#' Huber loss is quadratic near zero and linear in the tails; Tukey's biweight
#' is bounded and redescending. Their initial tuning constants are in
#' scaled-data units. With `recalculate_huber_delta = TRUE`, each cleaning
#' pass multiplies the original constant by a residual MAD before refitting.
#' For a one-step model this is the one-step residual MAD; for a multi-step
#' model it is the pooled MAD of all forecast errors on the current training
#' windows. Setting the flag to `FALSE` keeps the supplied constant fixed.
#'
#' Validation uses early stopping on the selected validation loss with patience
#' 20 and restores the best weights. MSE is also reported as a metric. The
#' selected loss can include model regularization penalties; if a robust-loss
#' tuning constant is recalculated, the updated loss is used during that
#' cleaning refit.
#' Randomly split windows overlap and can leak information between training and
#' validation; a separate temporal `val_data` series is preferable.
#'
#' With `backcast = TRUE`, a model with the same fitting settings is first
#' trained on the reversed series. Its `lag` forecasts are reversed and
#' prepended to the original series, and a forward model is fitted to that
#' extended series. Thus its cleaning passes can adjust the first original
#' observations, and its one-step residuals cover the entire original series.
#' The initial forward fit still uses the original, uncleaned observations.
#' This adds a full model fit and uses future information, so the resulting
#' training diagnostics are non-causal. The synthetic prefix is stored in
#' `backcast_history`, while the returned data and diagnostics correspond to
#' the original input series.
#'
#' @param data A univariate numeric vector, `ts`, `zoo`, `xts`, or tsibble
#'   series of length at least `lag + horizon`, with no missing values.
#' @param model_constructor Function called as `model_constructor(lag, horizon)`
#'   that returns an uncompiled keras3 model with input shape `(lag, 1)` and
#'   output shape `(horizon)`. This function compiles and trains the model.
#' @param lag Positive integer number of past observations per input window.
#' @param horizon Positive integer number of future targets per window.
#' @param val_data Optional finite numeric validation series, of
#'   length at least `lag + horizon`. Its windows use only this series.
#' @param loss One of `"mse"`, `"mae"`, `"huber"`, or `"tukey_biweight"`.
#' @param huber_delta Positive Huber transition constant; see Details.
#' @param n_epochs Positive maximum number of epochs for each fit.
#' @param batch_size Positive integer batch size.
#' @param verbose Keras training verbosity; positive values also report cleaning
#'   passes.
#' @param hampel_k1,hampel_k2,hampel_k3 Hampel thresholds in residual-MAD
#'   units, satisfying `0 < hampel_k1 <= hampel_k2 <= hampel_k3`.
#' @param recalculate_huber_delta Whether to rescale the Huber or Tukey tuning
#'   constant after each cleaning pass; see Details.
#' @param tukey_c Positive Tukey biweight cutoff; see Details.
#' @param n_cleaning_steps Non-negative integer number of cleaning and
#'   refitting passes after the initial fit. Zero disables cleaning.
#' @param cleaning_sliding_window Whether to use a centered rolling residual
#'   MAD for cleaning and training detection.
#' @param cleaning_sliding_window_width Positive integer rolling window width,
#'   no greater than the number of one-step residuals.
#' @param clear_weights_at_cleaning Whether to construct a fresh model before
#'   each cleaning refit instead of continuing from the current weights.
#' @param redescending_hampel_function Whether to use the redescending Hampel
#'   function rather than clipping at `hampel_k1`.
#' @param stand_method `"robust"` for median and MAD scaling or `"norm"` for
#'   mean and standard deviation. The selected scale must be positive.
#' @param seed Optional non-negative integer seed for R and TensorFlow.
#' @param validation_split Fraction in `[0, 1)` of randomly selected training
#'   windows used for validation. Cannot be combined with `val_data`.
#' @param lr_start,lr_end Positive initial and final learning rates for Adam's
#'   polynomial decay schedule. Each cleaning refit restarts Adam at the
#'   constant learning rate `lr_end`, for every loss.
#' @param steps Positive integer number of optimizer steps in the initial
#'   polynomial decay schedule.
#' @param model_name Name recorded for display in the fitted object.
#' @param backcast Whether to prepend a model-generated history before fitting
#'   the forward model. Default `FALSE`; see Details.
#' @references
#' \insertAllCited{}
#' @return A fitted object of class `robnn`; see [robnn-methods]. It contains
#'   the Keras `model`, the final fit `history`, scaling statistics, original
#'   and cleaned data, fitted values, and residual diagnostics. With
#'   `backcast = TRUE`, `backcast_history` holds the synthetic prefix in
#'   original units. `data` and
#'   `cleaned_data` in the object are in scaled units; `original_data` and
#'   `fitted_values` are in original units. `cleaned_data` is `NULL` when
#'   cleaning is disabled.
#' @seealso [LSTM()], [GRU()], [TCN()], [detect_outliers()]
#' @examples
#' \dontrun{
#' constructor <- function(lag, horizon) {
#'   input <- keras3::layer_input(shape = c(lag, 1L))
#'   output <- keras3::layer_flatten(input)
#'   output <- keras3::layer_dense(output, units = horizon)
#'   keras3::keras_model(input, output)
#' }
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- rob_nn(x, constructor, lag = 10, loss = "huber",
#'               n_cleaning_steps = 1, n_epochs = 10, verbose = 0)
#' predict(fit, steps_ahead = 5)
#' }
#' @export
rob_nn <- function(data, model_constructor, lag, horizon = 1, val_data = NULL, loss = "huber",
    huber_delta = 2, n_epochs = 20, batch_size = 64, verbose = 1, hampel_k1 = 2,
    hampel_k2 = 3, hampel_k3 = 4, recalculate_huber_delta = TRUE, tukey_c = 4.685,
    n_cleaning_steps = 7, cleaning_sliding_window = FALSE, cleaning_sliding_window_width = 50,
    clear_weights_at_cleaning = FALSE, redescending_hampel_function = TRUE,
    stand_method = "robust", seed = NULL, validation_split = 0, lr_start = 0.001, lr_end = 0.0001,
    steps = 5000, model_name = "robnn", backcast = FALSE) {
    validate_integer(lag, "lag", 1)
    validate_integer(horizon, "horizon", 1)
    input_series <- extract_series(data, "data", lag + horizon)
    data <- input_series$values
    if (!is.null(val_data))
        val_data <- extract_series(val_data, "val_data", lag + horizon)$values
    validate_integer(n_epochs, "n_epochs", 1)
    validate_integer(batch_size, "batch_size", 1)
    validate_integer(n_cleaning_steps, "n_cleaning_steps", 0)
    validate_integer(steps, "steps", 1)
    if (!is.null(seed)) validate_integer(seed, "seed", 0)
    if (!is.logical(backcast) || length(backcast) != 1L || is.na(backcast))
        stop("backcast must be TRUE or FALSE.", call. = FALSE)
    if (!loss %in% c("mse", "mae", "huber", "tukey_biweight"))
        stop("loss must be 'mse', 'mae', 'huber', or 'tukey_biweight'.", call. = FALSE)
    if (!stand_method %in% c("robust", "norm"))
        stop("stand_method must be 'robust' or 'norm'.", call. = FALSE)
    if (!is.numeric(validation_split) || length(validation_split) != 1L ||
        !is.finite(validation_split) || validation_split < 0 || validation_split >= 1)
        stop("validation_split must be between 0 (inclusive) and 1 (exclusive).", call. = FALSE)
    if (!is.null(val_data) && validation_split > 0)
        stop("Specify val_data or validation_split, not both.", call. = FALSE)
    if (validation_split > 0 && (round(validation_split * (length(data) - lag - horizon + 1)) < 1 ||
        round(validation_split * (length(data) - lag - horizon + 1)) >= length(data) - lag - horizon + 1))
        stop("validation_split must leave at least one training and one validation window.", call. = FALSE)
    if (any(!is.finite(c(huber_delta, tukey_c, lr_start, lr_end))) ||
        any(c(huber_delta, tukey_c, lr_start, lr_end) <= 0))
        stop("Loss tuning constants and learning rates must be positive and finite.", call. = FALSE)
    if (any(!is.finite(c(hampel_k1, hampel_k2, hampel_k3))) ||
        hampel_k1 <= 0 || hampel_k2 < hampel_k1 || hampel_k3 < hampel_k2)
        stop("Hampel thresholds must satisfy 0 < k1 <= k2 <= k3.", call. = FALSE)
    if (cleaning_sliding_window) {
        validate_integer(cleaning_sliding_window_width, "cleaning_sliding_window_width", 1)
        if (cleaning_sliding_window_width > length(data) - lag)
            stop("cleaning_sliding_window_width exceeds the number of residuals.", call. = FALSE)
    }
    if (backcast) {
        args <- mget(names(formals(rob_nn)), envir = environment())
        args$backcast <- FALSE
        args$data <- rev(data)
        reverse_fit <- do.call(rob_nn, args)
        history <- rev(as.numeric(predict(reverse_fit, steps_ahead = lag)))
        args$data <- c(history, data)
        object <- do.call(rob_nn, args)
        original_positions <- lag + seq_along(data)
        object$data <- object$data[original_positions]
        if (!is.null(object$cleaned_data))
            object$cleaned_data <- object$cleaned_data[original_positions]
        object$original_data <- object$original_data[original_positions]
        object$fitted_values <- object$fitted_values[original_positions]
        object$time <- input_series$time
        object$tsp <- input_series$tsp
        object$backcast_history <- history
        return(object)
    }
    original_data <- as.numeric(data)
    backcast_val_data <- if (is.null(val_data)) NULL else rev(val_data)
    original_huber_delta <- huber_delta
    original_tukey_c <- tukey_c
    loss_function <- switch(loss,
        "mse" = "mse",
        "mae" = "mae",
        "huber" = function(y_true, y_pred) { huber_loss(y_true, y_pred, delta = huber_delta) },
        "tukey_biweight" = function(y_true, y_pred) { tukey_biweight(y_true, y_pred, c = tukey_c) }
    )
    if (redescending_hampel_function) {
        hampel <- hampel2
    } else {
        hampel <- hampel1
    }
    if (stand_method == "robust") {
        location_data <- median(data)
        scale_data <- mad(data)
    } else {
        location_data <- mean(data)
        scale_data <- sd(data)
    }
    if (!is.finite(scale_data) || scale_data <= 0)
        stop("The selected data scale is zero or non-finite; choose data and a scaling method with positive scale.", call. = FALSE)
    if (!.python_environment$checked) check_python_environment()
    if (!is.null(seed)) {
        set.seed(seed)
        tf$keras$utils$set_random_seed(as.integer(seed))
    }
    data <- (original_data - location_data) / scale_data
    val_data <- if (!is.null(val_data)) (as.numeric(val_data) - location_data) / scale_data else NULL

    # fixed validation windows (temporal validation block), built once
    val_list <- NULL
    if (!is.null(val_data)) {
        vw <- make_xy(val_data, lag, horizon)
        val_list <- list(vw$X, vw$Y)
    }
    # training windows (+ optional random validation split) for a given series
    make_train <- function(series) {
        w <- make_xy(series, lag, horizon)
        if (!is.null(val_list)) {
            return(list(X = w$X, Y = w$Y, val = val_list))
        }
        if (validation_split > 0) {
            N <- dim(w$X)[1]
            idx <- sample(N, round(validation_split * N))
            return(list(X = w$X[-idx, , , drop = FALSE], Y = w$Y[-idx, , drop = FALSE],
                        val = list(w$X[idx, , , drop = FALSE], w$Y[idx, , drop = FALSE])))
        }
        list(X = w$X, Y = w$Y, val = NULL)
    }
    callbacks_for <- function(validation_data) {
        if (is.null(validation_data)) list() else list(
            callback_early_stopping(monitor = "val_loss", patience = 20, restore_best_weights = TRUE)
        )
    }
    # one-step-ahead predictions (first output) for every position of a series
    one_step_preds <- function(model, series) {
        as.matrix(predict(model, make_xy(series, lag, 1)$X, verbose = 0))[, 1]
    }

    build_model <- function() {
        model <- model_constructor(lag, horizon)
        optimizer <- tf$keras$optimizers$Adam(learning_rate = tf$keras$optimizers$schedules$PolynomialDecay(lr_start, steps, lr_end, 2))
        model %>% compile(
            optimizer = optimizer,
            loss = loss_function,
            metrics = list("mse")
        )
        return(model)
    }
    model <- build_model()

    tr <- make_train(data)
    hist <- model %>% fit(
        x = tr$X,
        y = tr$Y,
        validation_data = tr$val,
        epochs = round(n_epochs),
        batch_size = batch_size,
        verbose = verbose,
        callbacks = callbacks_for(tr$val)
    )

    current <- data              # series the one-step predictions are computed from
    full_cleaned_data <- NULL
    maes <- numeric(n_cleaning_steps)
    for (i in seq_len(n_cleaning_steps)) {
        if (verbose > 0) message("Cleaning step ", i, " of ", n_cleaning_steps)
        preds <- one_step_preds(model, current)
        resid <- preds - data[-(1:lag)]
        if (cleaning_sliding_window) {
            scale_estimators <- zoo::rollapply(resid, 
                width = cleaning_sliding_window_width, FUN = function(x) mad(x, center = 0), align = "center", fill = "extend")
        } else {
            scale_estimators <- mad(resid, center = 0)
        }
        check_residual_scale(scale_estimators)
        scaled_resids <- (data[-(1:lag)] - preds) / scale_estimators
        maes[i] <- mean(abs(data[-(1:lag)] - preds))
        hampel_resids <- hampel(scaled_resids, a = hampel_k1, b = hampel_k2, r = hampel_k3)
        cleaned_y <- hampel_resids * scale_estimators + preds
        full_cleaned_data <- c(data[1:lag], cleaned_y)

        # scale for the robust loss: step-1 MAD when horizon == 1 (as before),
        # otherwise pooled over all horizon steps on the windows the model was trained on
        loss_scale <- if (horizon == 1) mad(resid, center = 0) else
            mad(as.vector(predict(model, tr$X, verbose = 0) - tr$Y), center = 0)
        if (loss %in% c("huber", "tukey_biweight") && recalculate_huber_delta)
            check_residual_scale(loss_scale)

        current <- full_cleaned_data
        tr <- make_train(current)
        if (clear_weights_at_cleaning) model <- model_constructor(lag, horizon)
        if (loss == "huber" && recalculate_huber_delta) {
            huber_delta <- loss_scale * original_huber_delta
            loss_function <- function(y_true, y_pred) { huber_loss(y_true, y_pred, delta = huber_delta) }
        }
        if (loss == "tukey_biweight" && recalculate_huber_delta) {
            tukey_c <- loss_scale * original_tukey_c
            loss_function <- function(y_true, y_pred) { tukey_biweight(y_true, y_pred, c = tukey_c) }
        }
        optimizer <- tf$keras$optimizers$Adam(learning_rate = lr_end)
        model %>% compile(optimizer = optimizer, loss = loss_function, metrics = list("mse"))

        hist <- model %>% fit(
            x = tr$X,
            y = tr$Y,
            validation_data = tr$val,
            epochs = round(n_epochs),
            batch_size = batch_size,
            verbose = verbose,
            callbacks = callbacks_for(tr$val)
        )
    }

    preds <- one_step_preds(model, current)
    resid <- preds - data[-(1:lag)]
    if (cleaning_sliding_window) {
        scale_estimators <- zoo::rollapply(resid, 
            width = cleaning_sliding_window_width, FUN = function(x) mad(x, center = 0), align = "center", fill = "extend")
    } else {
        scale_estimators <- mad(resid, center = 0)
    }
    check_residual_scale(scale_estimators)
    scaled_resids <- (data[-(1:lag)] - preds) / scale_estimators

    object <- list(model = model, history = hist, lag = lag, horizon = horizon, data = data, scaled_resids = scaled_resids,
               scale_data = scale_data, location_data = location_data, maes = maes,
               cleaned_data = full_cleaned_data,
               resid_scale = if (cleaning_sliding_window) tail(scale_estimators, 1) else scale_estimators,
               hampel_pars = c(hampel_k1, hampel_k2, hampel_k3),
               redescending = redescending_hampel_function,
               original_data = original_data, loss = loss, stand_method = stand_method,
               n_cleaning_steps = n_cleaning_steps,
               fitted_values = c(rep(NA_real_, lag), preds * scale_data + location_data),
               time = input_series$time, tsp = input_series$tsp,
               backcast_args = list(model_constructor = model_constructor, lag = lag, horizon = horizon,
                   val_data = backcast_val_data,
                   loss = loss, huber_delta = original_huber_delta, n_epochs = n_epochs,
                   batch_size = batch_size, verbose = verbose, hampel_k1 = hampel_k1,
                   hampel_k2 = hampel_k2, hampel_k3 = hampel_k3,
                   recalculate_huber_delta = recalculate_huber_delta, tukey_c = original_tukey_c,
                   n_cleaning_steps = n_cleaning_steps, cleaning_sliding_window = cleaning_sliding_window,
                   cleaning_sliding_window_width = cleaning_sliding_window_width,
                   clear_weights_at_cleaning = clear_weights_at_cleaning,
                   redescending_hampel_function = redescending_hampel_function,
                   stand_method = stand_method, seed = seed, validation_split = validation_split,
                   lr_start = lr_start, lr_end = lr_end, steps = steps, model_name = model_name))
    object$model_name <- model_name
    class(object) <- "robnn"
    return(object)
}
