# ---------------------------------------------------------------------
# Windows: X is (n_w x lag x 1), Y is (n_w x horizon),
# n_w = length(series) - lag - horizon + 1.
# With horizon = 1 these are exactly the old one-step windows.
# ---------------------------------------------------------------------
make_xy <- function(series, lag, horizon = 1) {
    n_w <- length(series) - lag - horizon + 1
    idx_x <- outer(seq_len(n_w), 0:(lag - 1), "+")
    idx_y <- outer(seq_len(n_w), lag:(lag + horizon - 1), "+")
    list(X = array(series[idx_x], dim = c(n_w, lag, 1)),
         Y = matrix(series[idx_y], nrow = n_w))
}

hampel1 <- function(x, a = 2, ...) {
    inds1 <- which(abs(x) >= a)
    x[inds1] <- a * sign(x[inds1])
    return(x)
}

hampel2 <- function(x, a = 2, b = 3, r = 4) {
    inds1 <- which(abs(x) >= a & abs(x) < b)
    inds2 <- which(abs(x) >= b & abs(x) < r)
    inds3 <- which(abs(x) >= r)
    x[inds1] <- a * sign(x[inds1])
    x[inds2] <- a * (r - abs(x[inds2]))/(r - b) * sign(x[inds2])
    x[inds3] <- 0
    return(x)
}

tukey_biweight <- function(y_true, y_pred, c = 4.685) {
    residual <- y_true - y_pred
    is_small_loss <- op_abs(residual) <= c
    bounded_residual <- op_clip(residual / c, -1, 1)
    small_error_loss <- (c^2 / 6) * (1 - op_power(1 - op_square(bounded_residual), 3))
    big_error_loss <- op_square(c) / 6
    return(op_mean(tf$where(is_small_loss, small_error_loss, big_error_loss)))
}

tukey_biweight_r <- function(y_true, y_pred, c = 4.685) {
  residual <- y_true - y_pred
  is_small_loss <- abs(residual) <= c
  small_error_loss <- (c^2 / 6) * (1 - (1 - (residual / c)^2)^3)
  big_error_loss <- c^2 / 6
  loss <- ifelse(is_small_loss, small_error_loss, big_error_loss)
  return(mean(loss))
}

huber_loss <- function(y_true, y_pred, delta = 1) {
  residual <- y_true - y_pred
  is_small_error <- op_abs(residual) <= delta
  small_error_loss <- 0.5 * op_square(residual)
  big_error_loss <- delta * (op_abs(residual) - 0.5 * delta)
  return(op_mean(tf$where(is_small_error, small_error_loss, big_error_loss)))
}

# ---------------------------------------------------------------------
# Prediction. Works for any horizon: each forward pass gives `horizon`
# values; if steps_ahead > horizon, the blocks are chained recursively.
# horizon = 1 gives the old one-step recursion.
# histories: n_windows x (>= lag) matrix in raw units (newest value last).
# ---------------------------------------------------------------------
predict_windows <- function(object, histories, steps_ahead) {
  validate_integer(steps_ahead, "steps_ahead", 1)
  if (!is.matrix(histories) || !is.numeric(histories) || any(!is.finite(histories)))
    stop("histories must be a finite numeric matrix.", call. = FALSE)
  lag <- object$lag
  hz  <- if (is.null(object$horizon)) 1 else object$horizon
  stopifnot(ncol(histories) >= lag)
  histories <- histories[, (ncol(histories) - lag + 1):ncol(histories), drop = FALSE]
  X <- (histories - object$location_data) / object$scale_data
  n_blocks <- ceiling(steps_ahead / hz)
  out <- matrix(0, nrow(X), n_blocks * hz)
  for (b in seq_len(n_blocks)) {
    nxt <- matrix(as.numeric(predict(object$model, array(X, dim = c(nrow(X), lag, 1)),
                                     batch_size = 1024, verbose = 0)), nrow = nrow(X))
    out[, ((b - 1) * hz + 1):(b * hz)] <- nxt
    Xc <- cbind(X, nxt)
    X <- Xc[, (ncol(Xc) - lag + 1):ncol(Xc), drop = FALSE]
  }
  out[, seq_len(steps_ahead), drop = FALSE] * object$scale_data + object$location_data
}

#' @rdname robnn-methods
#' @param steps_ahead Positive integer number of values to forecast; defaults
#'   to the fitted model's `horizon`.
#' @param history Optional finite numeric vector in original units, with at
#'   least `lag` observations. Only its last `lag` values are used.
#' @export
predict.robnn <- function(object, steps_ahead = object$horizon, history = NULL, ...) {
  validate_integer(steps_ahead, "steps_ahead", 1)
  ts_info <- NULL
  if (is.null(history)) {
    d <- if (is.null(object$cleaned_data)) object$data else object$cleaned_data
    history <- tail(d, object$lag) * object$scale_data + object$location_data   # back to raw units
    ts_info <- object$tsp
  } else {
    history_series <- extract_series(history, "history", object$lag)
    history <- history_series$values
    ts_info <- history_series$tsp
  }
  validate_series(history, "history", object$lag)
  result <- predict_windows(object, matrix(tail(history, object$lag), nrow = 1), steps_ahead)[1, ]
  if (!is.null(ts_info)) {
    result <- stats::ts(result, start = ts_info[2L] + 1 / ts_info[3L], frequency = ts_info[3L])
  }
  result
}

score_causal <- function(object, data, history, clean) {
  lag <- object$lag
  if (!clean) {
    windows <- make_xy((c(history, data) - object$location_data) / object$scale_data, lag, 1)$X
    fitted <- as.matrix(predict(object$model, windows, batch_size = 1024, verbose = 0))[, 1L]
    return(fitted * object$scale_data + object$location_data)
  }
  buffer <- (history - object$location_data) / object$scale_data
  scaled <- (data - object$location_data) / object$scale_data
  fitted <- numeric(length(data))
  hp <- if (object$redecreasing) hampel2 else hampel1
  for (i in seq_along(data)) {
    fitted[i] <- as.array(object$model(array(buffer, dim = c(1L, lag, 1L)),
                                       training = FALSE))[1L, 1L]
    resid <- (scaled[i] - fitted[i]) / object$resid_scale
    value <- fitted[i] + hp(resid, object$hampel_pars[1L],
                            object$hampel_pars[2L], object$hampel_pars[3L]) * object$resid_scale
    buffer <- c(tail(buffer, lag - 1L), value)
  }
  fitted * object$scale_data + object$location_data
}

# One-step predictions (scaled space) for new raw observations following the training data.
# Windows come from c(cleaned training data, x_new).
predict_new_data <- function(object, x_new) {
  lag <- object$lag
  m   <- length(x_new)
  cd  <- if (is.null(object$cleaned_data)) object$data else object$cleaned_data
  series <- c(tail(cd, lag), (x_new - object$location_data) / object$scale_data)
  X <- make_xy(series, lag, 1)$X[seq_len(m), , , drop = FALSE]
  as.matrix(predict(object$model, X, batch_size = 1024, verbose = 0))[, 1]
}

# error_scale is in the model's scaled space (same units as object$resid_scale).
# causal = FALSE mimics training: windows from the previous-pass series (raw first, then cleaned),
# target = raw value; n_iter = number of passes.
clean_new_data <- function(object, x_raw, from, to, error_scale = NULL, causal = FALSE, n_iter = 1) {
  lag <- object$lag; loc <- object$location_data; sc <- object$scale_data
  hp  <- if (object$redecreasing) hampel2 else hampel1
  hpar <- object$hampel_pars
  resid_scale <- if (is.null(error_scale)) object$resid_scale else error_scale
  xs <- (x_raw[from:to] - loc) / sc
  if (!causal) {
    cur <- xs
    for (it in seq_len(n_iter)) {
      pred <- predict_new_data(object, cur * sc + loc)
      cur  <- pred + hp((xs - pred) / resid_scale, hpar[1], hpar[2], hpar[3]) * resid_scale
    }
    return(cur * sc + loc)
  }
  cd  <- if (is.null(object$cleaned_data)) object$data else object$cleaned_data
  buf <- tail(cd, lag)
  out <- numeric(length(xs))
  for (k in seq_along(out)) {
    pred <- as.array(object$model(array(buf, dim = c(1, lag, 1)), training = FALSE))[1, 1]
    cl   <- pred + hp((xs[k] - pred) / resid_scale, hpar[1], hpar[2], hpar[3]) * resid_scale
    out[k] <- cl
    buf <- c(buf[-1], cl)
  }
  out * sc + loc
}
