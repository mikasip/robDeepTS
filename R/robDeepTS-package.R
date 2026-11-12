#' Robust deep learning for time series forecasting and outlier detection
#'
#' Fit recurrent and temporal convolutional neural networks for univariate
#' forecasting and residual-based outlier detection. Its model architectures
#' include long short-term memory networks
#' \insertCite{HochreiterSchmidhuber1997;textual}{robDeepTS}, gated recurrent
#' units \insertCite{cho2014gru;textual}{robDeepTS}, and temporal convolutional
#' networks \insertCite{bai2018tcn;textual}{robDeepTS}. See [LSTM()], [GRU()],
#' [TCN()], and [rob_nn()] for model fitting and [detect_outliers()] for
#' detection.
#'
#' @references
#' \insertAllCited{}
#'
#' @encoding UTF-8
#' @keywords internal
#' @import keras3
#' @importFrom Rdpack reprompt
#' @importFrom tensorflow tf
#' @importFrom stats mad median predict sd
#' @importFrom utils tail
"_PACKAGE"
