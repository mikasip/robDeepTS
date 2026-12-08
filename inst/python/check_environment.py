import numpy
import tensorflow
import keras

print("NumPy:", numpy.__version__)
print("TensorFlow:", tensorflow.__version__)
print("Keras:", keras.__version__)
if keras.backend.backend() != "tensorflow":
    raise RuntimeError("Keras must use the TensorFlow backend")
tensorflow.reduce_sum(tensorflow.constant([1.0, 2.0])).numpy()
