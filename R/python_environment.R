.python_environment <- new.env(parent = emptyenv())
.python_environment$checked <- FALSE

python_check_output <- function(status, output) {
    abi_lines <- grepl(
        "compiled (against|using).*(numpy|c-api|api version)|numpy.*(binary incompatibility|dtype size changed)|_ARRAY_API not found",
        output, ignore.case = TRUE
    )
    if (status != 0L || any(abi_lines)) {
        details <- paste(unique(c(output[abi_lines], tail(output, 30L))), collapse = "\n")
        if (!nzchar(details)) details <- paste("Python check exited with status", status)
        stop(details, call. = FALSE)
    }
}

#' Check the Python environment used by robDeepTS
#'
#' Initialize reticulate's selected Python and check NumPy, TensorFlow, and
#' the Keras TensorFlow backend in a separate Python process and in the current
#' R session. This may take time and may cause reticulate to create its managed
#' environment. A successful check does not guarantee that model training will
#' work on every machine. Python 3.10 to 3.12 is supported, with 3.12
#' recommended. Python cannot be changed after
#' initialization; select
#' another environment in a fresh R session.
#'
#' The check runs automatically when the package is attached interactively
#' and before the first model fit in a session. Attach-time failures produce a
#' warning; fitting stops with an error. Call this function to rerun the check.
#'
#' @return Invisibly returns the reticulate Python configuration on success.
#' @export
check_python_environment <- function() {
    .python_environment$checked <- FALSE
    config <- NULL
    tryCatch({
        config <- reticulate::py_config()
        script <- system.file("python", "check_environment.py", package = "robDeepTS")
        if (!nzchar(script)) stop("Python environment check script not found.", call. = FALSE)
        stdout <- tempfile()
        stderr <- tempfile()
        on.exit(unlink(c(stdout, stderr)), add = TRUE)
        status <- system2(config$python, shQuote(script), stdout = stdout, stderr = stderr,
                          timeout = 120)
        output <- c(readLines(stdout, warn = FALSE), readLines(stderr, warn = FALSE))
        python_check_output(status, output)

        reticulate::import("numpy")
        reticulate::import("tensorflow")
        keras <- reticulate::import("keras")
        backend <- keras$backend$backend()
        if (!identical(backend, "tensorflow"))
            stop("Keras is using the '", backend, "' backend, not 'tensorflow'.",
                 call. = FALSE)
        .python_environment$checked <- TRUE
        invisible(config)
    }, error = function(e) {
        stop("robDeepTS could not verify the Python environment: ",
             conditionMessage(e),
             if (!is.null(config)) paste0("\nPython: ", config$python) else "",
             "\nRestart R, check reticulate::py_config(), and see ",
             "https://github.com/mikasip/robDeepTS#installation. ",
             "Select or repair the environment before Python is initialized.",
             call. = FALSE)
    })
}
