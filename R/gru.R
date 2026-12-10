#' Gated recurrent unit forecasting
#'
#' Fit a univariate gated recurrent unit (GRU) network, optionally using robust
#' scaling, loss, and iterative cleaning.
#'
#' The robustification methodology follows
#' \insertCite{Sipila2026;textual}{robDeepTS},
#' who also investigate its application to
#' GRU and TCN architectures.
#' See [rob_nn()] for methodological details.
#'
#' A GRU \insertCite{cho2014gru}{robDeepTS} processes an ordered sequence one
#' time step at a time and carries a
#' hidden state forward. Its reset gate controls how much of the previous
#' state contributes to a candidate update; its update gate controls how much
#' of that candidate replaces the existing state. This lets the unit retain
#' useful context or adapt it as new observations arrive, without the separate
#' cell state used by an LSTM. The simpler state and gating structure can be a
#' useful alternative when a recurrent model is desired with fewer moving
#' parts, while still allowing information to persist across time. Neither
#' architecture is universally preferable, so compare them on temporally
#' held-out data.
#'
#' Each training input is a window of `lag` observations. The network stacks
#' one GRU layer per entry of `hidden_units`: intermediate layers return their
#' output at every time step, and the final layer returns only its last hidden
#' output. A dense head maps that representation to all `horizon` future
#' values jointly. The length of `hidden_units` determines the number of GRU
#' layers, and each entry sets the number of units in that layer. For example,
#' `hidden_units = 32` creates one layer with 32 units, while
#' `hidden_units = c(64, 32, 16)` creates three layers with 64, 32, and 16
#' units. The default is two layers of 64 units. If supplied, `dropouts` must
#' contain one rate per layer; otherwise its default adapts to the number of
#' layers. Nonzero `dropouts` randomly omit layer outputs during training to help
#' limit overfitting; `l1` and `l2` penalize the input kernels. These
#' capacity controls should be chosen using validation data.
#'
#' @references
#' \insertAllCited{}
#' @encoding UTF-8
#'
#' @param data Univariate numeric series; see [rob_nn()] for supported
#'   classes and minimum length.
#' @param lag Positive integer number of past observations per input window.
#' @param horizon Positive integer number of future values predicted per window.
#' @param hidden_units Positive integer vector giving the units in each GRU
#'   layer; its length determines the number of GRU layers.
#' @param dropouts Dropout rates in `[0, 1)`, one per layer; zero or `FALSE`
#'   disables dropout for that layer.
#' @param l1,l2 Non-negative L1 and L2 input-kernel regularization strengths.
#' @param ... Shared training and robustness arguments passed to [rob_nn()],
#'   such as `loss`, `stand_method`, `n_cleaning_steps`, and `backcast`.
#' @return A fitted object of class `robnn`; see [robnn-methods].
#' @seealso [LSTM()], [TCN()], [rob_nn()], [detect_outliers()]
#' @examples
#' \dontrun{
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- GRU(x, lag = 10, loss = "huber", n_cleaning_steps = 1,
#'            n_epochs = 10, verbose = 0)
#' predict(fit, steps_ahead = 5)
#' }
#' @export
GRU <- function(data, lag, horizon = 1, hidden_units = c(64, 64), dropouts = rep(0, length(hidden_units)),
                l1 = 0.005, l2 = 0.005, ...) {
    if (length(hidden_units) != length(dropouts)) {
        stop("The length of 'dropouts' must be the same as the length of 'hidden_units'.")
    }
    validate_architecture(hidden_units, dropouts, l1, l2)
    model_constructor <- function(lag, horizon) {
        reg <- regularizer_l1_l2(l1 = l1, l2 = l2)
        input_layer <- layer_input(shape = c(lag, 1L))
        output_layer <- input_layer
        for (i in seq_along(hidden_units)) {
            output_layer <- output_layer %>%
                layer_gru(units = hidden_units[i], return_sequences = (i != length(hidden_units)),
                          kernel_regularizer = reg)
            if (dropouts[i]) output_layer <- output_layer %>% layer_dropout(rate = dropouts[i])
        }
        output_layer <- output_layer %>% layer_dense(units = horizon)
        keras_model(input_layer, output_layer)
    }
    rob_nn(data, model_constructor, lag = lag, horizon = horizon, model_name = "GRU", ...)
}
