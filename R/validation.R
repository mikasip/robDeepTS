validate_integer <- function(x, name, minimum) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
        x != floor(x) || x < minimum)
        stop(name, " must be an integer >= ", minimum, ".", call. = FALSE)
}

validate_series <- function(x, name, minimum) {
    if (!is.numeric(x) || !is.null(dim(x)) || length(x) < minimum ||
        any(!is.finite(x)))
        stop(name, " must be a finite numeric vector of length at least ",
             minimum, ".", call. = FALSE)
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
