#' Temporal convolutional network forecasting
#'
#' Fit a univariate temporal convolutional network (TCN), optionally using
#' robust scaling, loss, and iterative cleaning.
#'
#' The robustification methodology follows
#' \insertCite{Sipila2026;textual}{robDeepTS},
#' who also investigate its application to
#' GRU and TCN architectures.
#' See [rob_nn()] for methodological details.
#'
#' A TCN \insertCite{bai2018tcn}{robDeepTS} models an ordered series with 
#' one-dimensional convolutions rather
#' than a recurrent state. Causal padding restricts each convolutional output
#' to the current and earlier positions, so no future observation is used to
#' form a representation at a given time. Dilated convolutions space their
#' filters across the input: increasing dilation by block expands the history
#' that can influence the output without needing a very deep network.
#' This causal, dilated design is used in temporal convolutional networks.
#' Convolutions can process positions in parallel during training, which can
#' be useful when a fixed input window and efficient sequence computation are
#' preferred. The receptive field is finite, however, so it must be large
#' enough to cover the part of the `lag`-length history that should influence
#' the forecast.
#'
#' Each input is a window of `lag` observations. The network has one residual
#' block per entry of `hidden_units`; each block applies two ReLU-activated
#' convolutions with the same dilation, then adds the result to a skip
#' connection from the block input. The skip path gives information a direct
#' route through the stack and lets each block learn a refinement. A 1-by-1
#' convolution adjusts the skip path when the number of filters changes. The
#' final time-step representation feeds a dense head that predicts all
#' `horizon` future values jointly. `hidden_units` sets the filter count in
#' each block, and its length determines the number of residual blocks.
#' For example, `hidden_units = 32, dropouts = 0` creates one block with 32
#' filters, while `hidden_units = c(64, 32), dropouts = c(0, 0)` creates two
#' blocks with 64 and 32 filters. The default is three blocks of 32 filters.
#' Each block has two dilated convolutional layers, plus a 1-by-1 convolution
#' on the skip path when needed. `dropouts` must have one rate per block;
#' its default is zero for every block, as for the recurrent models.
#' `kernel_size` controls the
#' width of each convolution.
#' Nonzero `dropouts` randomly omit convolution outputs during training;
#' `l1` and `l2` penalize the dilated-convolution kernels. These options
#' control model capacity and should be assessed on validation data.
#'
#' With \eqn{B} blocks and kernel size \eqn{k}, the maximum receptive field is
#' \eqn{1 + 2(k-1)(2^B-1)} observations. Choose it at least as large as `lag`
#' if the last output should be able to use the whole input window; otherwise
#' older observations in the window cannot affect the forecast.
#'
#' @references
#' \insertAllCited{}
#'
#' @param data Univariate numeric series; see [rob_nn()] for supported
#'   classes and minimum length.
#' @param lag Positive integer number of past observations per input window.
#' @param horizon Positive integer number of future values predicted per window.
#' @param hidden_units Positive integer vector giving the filter count in each
#'   residual block; its length determines the number of blocks.
#' @param dropouts Dropout rates in `[0, 1)`, one per block; zero or `FALSE`
#'   disables dropout for that block.
#' @param kernel_size Positive integer kernel size for the dilated convolutions.
#' @param l1,l2 Non-negative L1 and L2 dilated-convolution kernel penalties.
#' @param ... Shared training and robustness arguments passed to [rob_nn()],
#'   such as `loss`, `stand_method`, `n_cleaning_steps`, and `backcast`.
#' @return A fitted object of class `robnn`; see [robnn-methods].
#' @seealso [LSTM()], [GRU()], [rob_nn()], [detect_outliers()]
#' @examples
#' \dontrun{
#' set.seed(1)
#' x <- as.numeric(arima.sim(list(ar = 0.6), n = 150))
#' fit <- TCN(x, lag = 10, loss = "huber", n_cleaning_steps = 1,
#'            n_epochs = 10, verbose = 0)
#' predict(fit, steps_ahead = 5)
#' }
#' @export
TCN <- function(data, lag, horizon = 1, hidden_units = c(32, 32, 32), dropouts = rep(0, length(hidden_units)),
                kernel_size = 3, l1 = 0.005, l2 = 0.005, ...) {
    if (length(hidden_units) != length(dropouts)) {
        stop("The length of 'dropouts' must be the same as the length of 'hidden_units'.")
    }
    validate_architecture(hidden_units, dropouts, l1, l2)
    validate_integer(kernel_size, "kernel_size", 1)
    model_constructor <- function(lag, horizon) {
        reg <- regularizer_l1_l2(l1 = l1, l2 = l2)
        input_layer <- layer_input(shape = c(lag, 1L))
        output_layer <- input_layer
        for (i in seq_along(hidden_units)) {
            n_units <- hidden_units[i]; dil <- 2L^(i - 1L)
            block <- output_layer %>%
                layer_conv_1d(filters = n_units, kernel_size = kernel_size, dilation_rate = dil,
                              padding = "causal", activation = "relu", kernel_regularizer = reg)
            if (dropouts[i]) block <- block %>% layer_dropout(rate = dropouts[i])
            block <- block %>%
                layer_conv_1d(filters = n_units, kernel_size = kernel_size, dilation_rate = dil,
                              padding = "causal", activation = "relu", kernel_regularizer = reg)
            if (dropouts[i]) block <- block %>% layer_dropout(rate = dropouts[i])
            skip <- if (i == 1L || hidden_units[i - 1L] != n_units)
                output_layer %>% layer_conv_1d(filters = n_units, kernel_size = 1L) else output_layer
            output_layer <- layer_add(list(skip, block))
        }
        # only the last time step feeds the head (its receptive field covers the window)
        output_layer <- output_layer %>% layer_cropping_1d(cropping = c(lag - 1L, 0L)) %>%
            layer_flatten() %>% layer_dense(units = horizon)
        keras_model(input_layer, output_layer)
    }
    rob_nn(data, model_constructor, lag = lag, horizon = horizon, model_name = "TCN", ...)
}
