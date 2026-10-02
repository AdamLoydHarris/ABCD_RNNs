# constraints.py - no imports from your own modules
import numpy as np
import tensorflow as tf
from tensorflow import keras

@keras.utils.register_keras_serializable(package='goal_planning')
class DalesLaw(tf.keras.constraints.Constraint):
    def __init__(self, ei_vector):
        self.ei_vector = tf.constant(ei_vector, dtype=tf.float32)
    
    def __call__(self, w):
        # w shape: (units, 4*units)
        # ei_vector shape: (units,)
        # need to tile along axis=0 to match LSTM architecture: (units, 4*units)
        ei_tiled = tf.tile(
            self.ei_vector[tf.newaxis, :],  # shape: (1, units)
            [w.shape[0], 1]                 # (units, units)
        )
        ei_tiled = tf.tile(ei_tiled, [1, 4])  # shape: (units, 4*units)
        return tf.abs(w) * ei_tiled
    
    def get_config(self):
        return {'ei_vector': self.ei_vector.numpy().tolist()}
