#' Methods for fitted robnn models
#'
#' The S3 methods below provide model printing, summaries, plots, and
#' forecasting. `print.robnn()` displays the model architecture name and
#' fitting settings. `summary.robnn()` computes in-sample one-step MAE and
#' RMSE against the original observations and reports the residual MAD in
#' original units; `print.summary.robnn()` displays those results.
#' `plot.robnn()` plots the original series and fitted values, and can
#' optionally highlight observations exceeding a residual-MAD threshold.
#' `predict.robnn()` returns forecasts in original units. Each prediction pass
#' produces one fitted `horizon`-length block; longer requests recursively
#' append predicted blocks to the history and truncate the final block when
#' needed. Its default history is the cleaned training tail when cleaning was
#' used, or the original training tail otherwise.
#'
#' @name robnn-methods
#' @aliases print.robnn summary.robnn print.summary.robnn plot.robnn predict.robnn
#' @param object A fitted `robnn` object.
#' @param ... Additional arguments: graphical parameters for `plot()`, ignored
#'   by the other methods.
#' @return `predict()` returns forecasts in original units as a `ts` for `ts`
#'   training data (or an explicitly supplied `ts` history), and otherwise a
#'   numeric vector; `summary()`
#'   returns an object of class `summary.robnn`; print and plot methods return
#'   their input invisibly.
#' @seealso [rob_nn()], [detect_outliers()]
NULL

#' @rdname robnn-methods
#' @param x A fitted `robnn` object, or a `summary.robnn` object for its print
#'   method.
#' @export
print.robnn <- function(x, ...) {
    cat("Robust forecasting model:", x$model_name, "\n")
    cat("Observations:", length(x$original_data), "  Lag:", x$lag,
        "  Horizon:", x$horizon, "\n")
    cat("Loss:", x$loss, "  Scaling:", x$stand_method,
        "  Cleaning steps:", x$n_cleaning_steps, "\n")
    invisible(x)
}

#' @rdname robnn-methods
#' @export
summary.robnn <- function(object, ...) {
    residuals <- object$original_data - object$fitted_values
    result <- list(model = object$model_name, n = length(residuals),
                   lag = object$lag, horizon = object$horizon,
                   loss = object$loss, scaling = object$stand_method,
                   cleaning_steps = object$n_cleaning_steps,
                   mae = mean(abs(residuals), na.rm = TRUE),
                   rmse = sqrt(mean(residuals^2, na.rm = TRUE)),
                   residual_scale = object$resid_scale * object$scale_data)
    class(result) <- "summary.robnn"
    result
}

#' @rdname robnn-methods
#' @export
print.summary.robnn <- function(x, ...) {
    cat("Model:", x$model, "\n")
    cat("Observations:", x$n, "  Lag:", x$lag, "  Horizon:", x$horizon, "\n")
    cat("Loss:", x$loss, "  Scaling:", x$scaling,
        "  Cleaning steps:", x$cleaning_steps, "\n")
    cat("In-sample one-step MAE:", format(x$mae),
        "  RMSE:", format(x$rmse), "\n")
    cat("Residual MAD (original units):", format(x$residual_scale), "\n")
    invisible(x)
}

#' @rdname robnn-methods
#' @param threshold Optional positive residual-MAD threshold for highlighting
#'   outliers.
#' @param xlab,ylab Plot axis labels.
#' @export
plot.robnn <- function(x, threshold = NULL, xlab = "Index", ylab = "Value", ...) {
    y <- x$original_data
    if (!is.null(threshold)) detected <- detect_outliers(x, threshold, backcast = FALSE)
    graphics::plot(seq_along(y), y, type = "l", xlab = xlab, ylab = ylab, ...)
    graphics::lines(seq_along(y), x$fitted_values, col = "blue")
    if (!is.null(threshold)) {
        idx <- which(detected$outlier)
        graphics::points(idx, y[idx], col = "red", pch = 19)
    }
    invisible(x)
}

#' Detect outliers with large one-step residuals
#'
#' Score training or new data using one-step prediction
#' residuals standardized by the fitted residual MAD.
#'
#' Following \insertCite{Sipila2026;textual}{robDeepTS}, an observation is
#' flagged as an outlier when its one-step prediction residual is large
#' relative to the residual scale of the fitted robust model, that is, when
#'
#' \deqn{
#' \frac{|y_t-\hat{y}_t|}{\hat{\sigma}} > c,
#' }
#'
#' where \eqn{\hat{\sigma}} is the fitted residual MAD around zero, computed
#' with the default MAD consistency factor, and \eqn{c} is the value supplied
#' through `threshold`. The inequality is strict. The threshold is not a
#' significance level or a guaranteed false-positive rate. The rule is
#' designed for isolated point outliers; in the study of
#' \insertCite{Sipila2026;textual}{robDeepTS} it performed less well for
#' persistent pattern outliers. For a model fitted without training
#' backcasting, `backcast = FALSE` leaves the first `lag` observations unscored.
#'
#' By default, the original training observations are scored against in-sample
#' fitted values. If cleaning was performed, fitted values use cleaned training
#' histories but residuals compare them with original observations. This is an
#' in-sample diagnostic, not a test-set performance estimate.
#'
#' If `data` is supplied, it is treated as a separate segment, for example
#' a later batch from the same time series. The training tail is not used
#' as its initial history. By default, observations are Hampel-cleaned before
#' being used in later prediction windows: the Hampel-adjusted residual is
#' added to the prediction. Reported observations remain original, and their
#' residuals compare them with predictions based on prior histories.
#' With `backcast = FALSE`, the first `lag` observations
#' supply the initial history and are not scored.
#' Set `clean_history = FALSE` to use the original observations instead.
#' The forward model and residual scale are not refitted. With rolling scales,
#' training scores use the corresponding rolling MADs; new data and
#' the backcasted initial observations use the last training residual MAD.
#'
#' When needed, `backcast = TRUE` trains an additional model with the original
#' fitting settings on the reversed series. Its forecasts provide a
#' synthetic history before the first observation. The forward model then scores
#' the initial observations using that history. This adds a full model fit and
#' uses future observations to construct the initial history, so it is an
#' in-sample, non-causal diagnostic, not online detection. Earlier fitted
#' objects without stored fitting settings require `backcast = FALSE`. For
#' training data, later scores remain the original in-sample diagnostics: they
#' do not use the separately cleaned backcasted initial observations.
#' If the model was fitted with `rob_nn(backcast = TRUE)`, training scores
#' already cover the original series, and no additional model is fitted
#' regardless of this function's `backcast` argument. For supplied `data`,
#' this function's `backcast` argument retains the behavior described above.
#'
#' @param object A fitted `robnn` model.
#' @param threshold Positive finite absolute standardized-residual threshold.
#' @param data Optional new univariate series segment of length at least
#'   `object$lag + 1`; defaults to the original training series. When
#'   `backcast = TRUE`, it must also have length at least
#'   `object$lag + object$horizon`. See [rob_nn()] for supported classes.
#' @param backcast Whether to fit a reversed-series model to construct an
#'   initial history and score the first `lag` observations when necessary.
#'   Default `TRUE`; see Details.
#' @param clean_history Whether to Hampel-clean observations before using them
#'   in later windows for new data and backcasted initial observations.
#'   Default `TRUE`.
#' @return A data frame with `index`, `observation`, `fitted`, `residual`,
#'   `standardized_residual`, and logical `outlier` columns. A `time` column is
#'   also included for time-indexed input.
#' @seealso [rob_nn()], [robnn-methods]
#' @references
#' \insertAllCited{}
#' @examples
#' \dontrun{
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- LSTM(x, lag = 10, n_epochs = 10, n_cleaning_steps = 1, verbose = 0)
#' flags <- detect_outliers(fit, threshold = 3, backcast = FALSE)
#' flags[which(flags$outlier), ]
#' }
#' @export
detect_outliers <- function(object, threshold, data = NULL, backcast = TRUE, clean_history = TRUE) {
    if (!inherits(object, "robnn"))
        stop("object must be a fitted robnn model.", call. = FALSE)
    if (!is.numeric(threshold) || length(threshold) != 1L ||
        !is.finite(threshold) || threshold <= 0)
        stop("threshold must be a positive finite number.", call. = FALSE)
    if (!is.logical(backcast) || length(backcast) != 1L || is.na(backcast) ||
        !is.logical(clean_history) || length(clean_history) != 1L || is.na(clean_history))
        stop("backcast and clean_history must be TRUE or FALSE.", call. = FALSE)
    lag <- object$lag
    training <- is.null(data)
    if (training) {
        data <- object$original_data
        time <- object$time
        fitted <- object$fitted_values
        score <- if (is.null(object$backcast_history))
            c(rep(NA_real_, lag), object$scaled_resids) else object$scaled_resids
    } else {
        input <- extract_series(data, "data", lag + 1L)
        data <- input$values
        time <- input$time
        fitted <- rep(NA_real_, length(data))
    }
    if (backcast && !(training && !is.null(object$backcast_history))) {
        if (is.null(object$backcast_args))
            stop("This fitted object does not contain backcasting settings; refit it or use backcast = FALSE.",
                 call. = FALSE)
        validate_series(data, "data", lag + object$horizon)
        reverse_fit <- do.call(rob_nn, c(list(data = rev(data)), object$backcast_args))
        history <- rev(as.numeric(predict(reverse_fit, steps_ahead = lag)))
        n_score <- if (training) lag else length(data)
        fitted[seq_len(n_score)] <- score_causal(object, data[seq_len(n_score)], history, clean_history)
    } else if (!training) {
        fitted[-seq_len(lag)] <- score_causal(object, data[-seq_len(lag)], data[seq_len(lag)], clean_history)
    }
    if (!training) score <- (data - fitted) / (object$resid_scale * object$scale_data)
    else if (backcast && is.null(object$backcast_history)) score[seq_len(lag)] <- (data[seq_len(lag)] - fitted[seq_len(lag)]) /
        (object$resid_scale * object$scale_data)
    result <- data.frame(index = seq_along(data), observation = data,
                         fitted = fitted, residual = data - fitted,
                         standardized_residual = score, outlier = abs(score) > threshold)
    if (!is.null(time)) result <- cbind(result["index"], time = time, result[-1L])
    result
}
