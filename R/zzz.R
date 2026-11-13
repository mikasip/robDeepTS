.onLoad <- function(libname, pkgname) {
    if (.Platform$OS.type == "windows" && !reticulate::py_available(initialize = FALSE)) {
        reticulate::py_require(python_version = ">=3.10,<3.13")
    }
}
