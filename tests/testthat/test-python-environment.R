test_that("Python diagnostics distinguish ABI errors from TensorFlow notices", {
    notice <- c("WARNING: All log messages before absl::InitializeLog()",
                "oneDNN custom operations are on.")
    expect_no_error(robDeepTS:::python_check_output(0L, notice))
    abi <- "RuntimeError: module was compiled against NumPy C-API version 0x12 (NumPy 2.0) but the running NumPy has C-API version 0x11."
    expect_error(robDeepTS:::python_check_output(0L, c(notice, abi)), "compiled against")
    expect_error(robDeepTS:::python_check_output(0L, "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0.0"), "compiled using")
    expect_error(robDeepTS:::python_check_output(0L, c(abi, rep("other output", 40))),
                 "compiled against")
    expect_error(robDeepTS:::python_check_output(1L, "ModuleNotFoundError: No module named 'tensorflow'"),
                 "ModuleNotFoundError")
    expect_error(robDeepTS:::python_check_output(124L, character()), "status 124")
})

test_that("model fitting stops when the environment check fails", {
    env <- robDeepTS:::.python_environment
    old <- env$checked
    on.exit(env$checked <- old)
    env$checked <- FALSE
    local_mocked_bindings(
        check_python_environment = function() stop("Python environment check failed"),
        .package = "robDeepTS"
    )
    expect_error(LSTM(1:20, lag = 2, n_epochs = 1), "Python environment check failed")
})
