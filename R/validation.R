validate_integer <- function(x, name, minimum) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
        x != floor(x) || x < minimum)
        stop(name, " must be an integer >= ", minimum, ".", call. = FALSE)
}

validate_series <- function(x, name, minimum) {
    if (!is.numeric(x) || !is.null(dim(x)) || length(x) < minimum)
        stop(name, " must be a univariate numeric series of length at least ",
             minimum, ".", call. = FALSE)
    if (anyNA(x))
        stop(name, " contains missing values; interpolate or remove them before fitting or detection.",
             call. = FALSE)
    if (any(!is.finite(x)))
        stop(name, " contains non-finite values.", call. = FALSE)
}

extract_series <- function(x, name, minimum) {
    time <- NULL
    ts_info <- NULL
    if (inherits(x, "tbl_ts")) {
        if (!requireNamespace("tsibble", quietly = TRUE))
            stop("The tsibble package is required for tsibble input.", call. = FALSE)
        keys <- tsibble::key_vars(x)
        index <- tsibble::index_var(x)
        value_names <- setdiff(names(x), c(keys, index))
        if (nrow(tsibble::key_data(x)) != 1L)
            stop(name, " must contain only one tsibble key.", call. = FALSE)
        if (length(value_names) != 1L || !is.numeric(x[[value_names]]))
            stop(name, " must contain exactly one numeric value column.", call. = FALSE)
        time <- x[[index]]
        if (anyNA(time) || is.unsorted(time, strictly = TRUE))
            stop(name, " must have a non-missing, strictly increasing time index.", call. = FALSE)
        x <- x[[value_names]]
    } else if (inherits(x, "zoo")) {
        time <- zoo::index(x)
        x <- zoo::coredata(x)
        if (!is.null(dim(x))) {
            if (ncol(x) != 1L)
                stop(name, " must contain exactly one value column.", call. = FALSE)
            x <- x[, 1L]
        }
    } else if (is.ts(x)) {
        if (!is.null(dim(x)))
            stop(name, " must be a univariate time series.", call. = FALSE)
        time <- as.numeric(stats::time(x))
        ts_info <- stats::tsp(x)
        x <- as.numeric(x)
    }
    validate_series(x, name, minimum)
    list(values = as.numeric(x), time = time, tsp = ts_info)
}

check_residual_scale <- function(x) {
    if (any(!is.finite(x)) || any(x <= 0))
        stop("Residual MAD is zero or non-finite; residuals cannot be standardized.",
             call. = FALSE)
}

validate_architecture <- function(hidden_units, dropouts, l1, l2) {
    if (!is.numeric(hidden_units) || !length(hidden_units) ||
        any(!is.finite(hidden_units)) || any(hidden_units < 1) ||
        any(hidden_units != floor(hidden_units)))
        stop("hidden_units must contain positive integers.", call. = FALSE)
    if (!(is.numeric(dropouts) || is.logical(dropouts)) ||
        any(!is.finite(dropouts)) || any(dropouts < 0 | dropouts >= 1))
        stop("dropouts must contain rates in [0, 1).", call. = FALSE)
    if (length(l1) != 1 || length(l2) != 1 ||
        !is.numeric(l1) || !is.numeric(l2) ||
        any(!is.finite(c(l1, l2))) || any(c(l1, l2) < 0))
        stop("l1 and l2 must be non-negative finite numbers.", call. = FALSE)
}
