#' Long short-term memory forecasting
#'
#' Fit a univariate long short-term memory (LSTM) network, optionally using
#' robust scaling, loss, and iterative cleaning.
#'
#' An LSTM \insertCite{HochreiterSchmidhuber1997}{robDeepTS} processes an ordered sequence one time step at a time, carrying a
#' learned state forward so later predictions can depend on earlier values.
#' Its cell state is an explicit path for information across the sequence.
#' Three gates regulate this path: the forget gate controls what to retain,
#' the input gate controls what new information to write, and the output gate
#' controls what part of the state to expose as the hidden output. This design
#' helps the network learn which patterns to preserve over many steps, and can
#' be useful when the forecast depends on longer-term context as well as recent
#' changes. It does not guarantee that an LSTM will outperform a simpler model;
#' the choice should be assessed on temporally held-out data.
#'
#' Each training input is a window of `lag` observations. The network stacks
#' one LSTM layer per entry of `hidden_units`: intermediate layers pass their
#' output at every time step to the next layer, while the final layer supplies
#' only its last output to a dense head. That head predicts all `horizon`
#' future values jointly. Thus the model learns a direct multi-step mapping
#' from a history window to a forecast block rather than generating each
#' forecast step with a separate output layer. The length of `hidden_units`
#' determines the number of LSTM layers, and each entry sets the number of
#' units in that layer. For example, `hidden_units = 32` creates one layer
#' with 32 units, while `hidden_units = c(64, 32, 16)` creates three layers
#' with 64, 32, and 16 units. The default is two layers of 64 units.
#' If supplied, `dropouts` must contain one rate per layer; otherwise its
#' default adapts to the number of layers. Nonzero `dropouts` randomly omit layer
#' outputs during training to help limit overfitting, while `l1` and `l2`
#' penalize the input kernels to discourage overly complex fits. These
#' controls can help when capacity needs to be limited, but should be tuned
#' using validation data.
#'
#' @references
#' \insertAllCited{}
#'
#' @param data Univariate numeric series; see [rob_nn()] for supported
#'   classes and minimum length.
#' @param lag Positive integer number of past observations per input window.
#' @param horizon Positive integer number of future values predicted per window.
#' @param hidden_units Positive integer vector giving the units in each LSTM
#'   layer; its length determines the number of LSTM layers.
#' @param dropouts Dropout rates in `[0, 1)`, one per layer; zero or `FALSE`
#'   disables dropout for that layer.
#' @param l1,l2 Non-negative L1 and L2 input-kernel regularization strengths.
#' @param ... Shared training and robustness arguments passed to [rob_nn()],
#'   such as `loss`, `stand_method`, `n_cleaning_steps`, and `backcast`.
#' @return A fitted object of class `robnn`; see [robnn-methods].
#' @seealso [GRU()], [TCN()], [rob_nn()], [detect_outliers()]
#' @examples
#' \dontrun{
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- LSTM(x, lag = 10, loss = "huber", n_cleaning_steps = 1,
#'             n_epochs = 10, verbose = 0)
#' predict(fit, steps_ahead = 5)
#' }
#' @export
LSTM <- function(data, lag, horizon = 1, hidden_units = c(64, 64), dropouts = rep(0, length(hidden_units)),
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
                layer_lstm(units = hidden_units[i], return_sequences = (i != length(hidden_units)),
                           kernel_regularizer = reg)
            if (dropouts[i]) output_layer <- output_layer %>% layer_dropout(rate = dropouts[i])
        }
        output_layer <- output_layer %>% layer_dense(units = horizon)   # direct multi-step head
        keras_model(input_layer, output_layer)
    }
    rob_nn(data, model_constructor, lag = lag, horizon = horizon, model_name = "LSTM", ...)
}
