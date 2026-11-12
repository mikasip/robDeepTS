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
#' @return `predict()` returns a numeric vector in original units; `summary()`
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
    if (!is.null(threshold)) detected <- detect_outliers(x, threshold)
    graphics::plot(seq_along(y), y, type = "l", xlab = xlab, ylab = ylab, ...)
    graphics::lines(seq_along(y), x$fitted_values, col = "blue")
    if (!is.null(threshold)) {
        idx <- which(detected$outlier)
        graphics::points(idx, y[idx], col = "red", pch = 19)
    }
    invisible(x)
}

#' Detect observations with large one-step residuals
#'
#' Score training or independent observations using one-step prediction
#' residuals standardized by the fitted residual MAD.
#'
#' An observation is flagged if its absolute standardized residual is strictly
#' greater than `threshold`. The MAD is calculated around zero, with the
#' default MAD consistency factor. The threshold is not a significance level
#' or a guaranteed false-positive rate. The first `lag` observations provide
#' history and have missing fitted values, residuals, scores, and flags.
#'
#' By default, the original training observations are scored against in-sample
#' fitted values. If cleaning was performed, fitted values use cleaned training
#' histories but residuals compare them with original observations. This is an
#' in-sample diagnostic, not a test-set performance estimate.
#'
#' If `data` is supplied, it is treated as an independent series: its own
#' previous, uncleaned values supply the input windows, not the training tail.
#' The model and residual scale are not refitted. With rolling scales, training
#' scores use the corresponding rolling MADs and independent data use the
#' last training residual MAD.
#'
#' @param object A fitted `robnn` model.
#' @param threshold Positive finite absolute standardized-residual threshold.
#' @param data Optional independent finite numeric vector of length at least
#'   `object$lag + 1`; defaults to the original training series.
#' @return A data frame with `index`, `observation`, `fitted`, `residual`,
#'   `standardized_residual`, and logical `outlier` columns.
#' @seealso [rob_nn()], [robnn-methods]
#' @examples
#' \dontrun{
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- LSTM(x, lag = 10, n_epochs = 10, n_cleaning_steps = 1, verbose = 0)
#' flags <- detect_outliers(fit, threshold = 3)
#' flags[which(flags$outlier), ]
#' }
#' @export
detect_outliers <- function(object, threshold, data = NULL) {
    if (!inherits(object, "robnn"))
        stop("object must be a fitted robnn model.", call. = FALSE)
    if (!is.numeric(threshold) || length(threshold) != 1L ||
        !is.finite(threshold) || threshold <= 0)
        stop("threshold must be a positive finite number.", call. = FALSE)
    lag <- object$lag
    if (is.null(data)) {
        data <- object$original_data
        fitted <- object$fitted_values
        score <- c(rep(NA_real_, lag), object$scaled_resids)
    } else {
        validate_series(data, "data", lag + 1L)
        scaled <- (data - object$location_data) / object$scale_data
        windows <- make_xy(scaled, lag, 1L)$X
        fitted_scaled <- as.matrix(predict(object$model, windows,
                                            batch_size = 1024, verbose = 0))[, 1L]
        fitted <- c(rep(NA_real_, lag),
                    fitted_scaled * object$scale_data + object$location_data)
        score <- (data - fitted) / (object$resid_scale * object$scale_data)
    }
    data.frame(index = seq_along(data), observation = as.numeric(data),
               fitted = fitted, residual = as.numeric(data) - fitted,
               standardized_residual = score, outlier = abs(score) > threshold)
}
