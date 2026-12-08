.onLoad <- function(libname, pkgname) {
    if (.Platform$OS.type == "windows" && !reticulate::py_available(initialize = FALSE)) {
        reticulate::py_require(python_version = ">=3.10,<3.13")
    }
}

.onAttach <- function(libname, pkgname) {
    if (interactive()) {
        packageStartupMessage("robDeepTS: checking Python and TensorFlow; this may take a while.")
        tryCatch(check_python_environment(), error = function(e) {
            warning(conditionMessage(e), call. = FALSE, immediate. = TRUE)
        })
    }
}
