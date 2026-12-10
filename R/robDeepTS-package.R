#' Robust Deep Learning for Time Series Forecasting
#' and Outlier Detection
#'
#' @description
#' The package provides robust neural network methods for
#' univariate time series forecasting and outlier detection.
#' The underlying robustification methodology is described by
#' \insertCite{Sipila2026;textual}{robDeepTS}.
#'
#' @details
#' The methodology combines robust standardization, robust
#' loss functions, and iterative residual-based cleaning
#' of the training series. The available architectures are long short-term
#' memory networks \insertCite{HochreiterSchmidhuber1997}{robDeepTS}, gated
#' recurrent units \insertCite{cho2014gru}{robDeepTS}, and temporal
#' convolutional networks \insertCite{bai2018tcn}{robDeepTS}.
#'
#' The main functions are:
#'
#' \describe{
#'   \item{\code{\link{LSTM}}}{
#'     Long short-term memory networks.}
#'   \item{\code{\link{GRU}}}{
#'     Gated recurrent unit networks.}
#'   \item{\code{\link{TCN}}}{
#'     Temporal convolutional networks.}
#'   \item{\code{\link{rob_nn}}}{
#'     Robust training of user-defined neural networks.}
#'   \item{\code{\link{detect_outliers}}}{
#'     Residual-based outlier detection.}
#'   \item{\code{\link{check_python_environment}}}{
#'     Diagnostics for the Python and TensorFlow environment.}
#' }
#'
#' @section Citation:
#' When using the package in scientific publications,
#' please cite the software and the methodological paper;
#' see `citation("robDeepTS")`.
#'
#' @references
#' \insertAllCited{}
#'
#' @seealso [LSTM()], [GRU()], [TCN()],
#'   [rob_nn()], [detect_outliers()]
#'
#' @encoding UTF-8
#' @keywords internal
#' @import keras3
#' @importFrom Rdpack reprompt
#' @importFrom tensorflow tf
#' @importFrom stats mad median predict sd
#' @importFrom utils tail
"_PACKAGE"
