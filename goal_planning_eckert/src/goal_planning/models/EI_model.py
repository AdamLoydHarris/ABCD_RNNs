# -*- coding: utf-8 -*-
"""
Created on Thur April 23

"""
import h5py
import numpy as np
from pathlib import Path
from tensorflow import keras
from keras import layers
import tensorflow as tf

# own modules
from goal_planning.training.prepare_data import prepare_training_data, load_hdf5_data

from goal_planning.models.DalesLaw import DalesLaw
    

def build_EI_RNN(num_locations: int = 9,
                      window_size: int = 25,
                      lstm_units: int = 128,
                      learning_rate: float = 0.001,
                      dropout: float = 0.1,
                      EI_matrix = None):

       """
       Build LSTM model for next-goal prediction incorporating Dale's law. 
       Default architecture: 
              Input: (window_size , num_locs + 1)
              LSTM: hidden lstm_units
              learning_rate, drop_out (applied to LSTM inputs and connections). 
              EI_matrix: numpy array of shape (lstm_units, lstm_units) containing 1 for excitatory neurons and -1 for inhibitory neurons.
       Returns sequential, untrained model. 
       """
       input_features = num_locations + 1

       # Seq model. Input layer: 25 * 10 inputs (9 loc, 1 reward)
       # LSTM layer: reads inputs, updates hidden states, compressed representations, customized with Dale's law constraints
       # Dense layer: convert 128 hidden states into prob dist over 9 locs (where next reward will be)

       ei_vector = np.diag(EI_matrix)

       lstm_layer = layers.LSTM(
              lstm_units,
              recurrent_constraint=DalesLaw(ei_vector),
              kernel_constraint=tf.keras.constraints.NonNeg(),
              name='lstm'
              )
       
       model = keras.Sequential([
              keras.Input(shape=(window_size, input_features), name='input'),
              lstm_layer,
              layers.Dense(num_locations, activation='softmax', name='output')
       ])

       # Training configuration: use Adams optimizer & cross entropy loss
       model.compile(
              optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy']
       )

       return model


if __name__ == '__main__': 

       model = build_EI_RNN()
