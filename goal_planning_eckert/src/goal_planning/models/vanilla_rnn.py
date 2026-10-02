# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 13:48:04 2026

@author: annae
"""
# %%
import h5py
import numpy as np
from pathlib import Path
from tensorflow import keras
from keras import layers

# own modules
from goal_planning.training.prepare_data import prepare_training_data, load_hdf5_data


def build_vanilla_RNN(num_locations: int = 9,
                      window_size: int = 25,
                      lstm_units: int = 128,
                      learning_rate: float = 0.001,
                      dropout: float = 0.1,
                      model_name: str = 'sequential'):

       """
       Build LSTM model for next-goal prediction.
       The vanilla version has 1 input layer, 1 LSTM recurrent layer, and 1 dense output layer. 
       It produces a probability distribution over the 9 locations of the grid.

       Default architecture: 
              Input: (window_size , num_locs + 1)
              LSTM: hidden lstm_units
              learning_rate, drop_out (applied to LSTM inputs and connections).

       This model has roughly 70k parameters (= 4*(H(H+D)+H)) where H=128 and D=10 by default.
       model.weight is 5 tensors of shape 512 (128*4, each lstm_unit has input, forget, update and output gate with own weights)
       --> The 5 tensors are 3 from LSTM
       Returns sequential, untrained model. 
       """
       input_features = num_locations + 1

       # Seq model. Input layer: 25 * 10 inputs (9 loc, 1 reward)
       # LSTM layer: reads inputs, updates hidden states, compressed representations
       # Dense layer: convert 128 hidden states into prob dist over 9 locs (where next reward will be)
       model = keras.Sequential([
              keras.Input(shape=(window_size, input_features), name='input'),
              layers.LSTM(
                     lstm_units,
                     return_sequences=False,
                     dropout=dropout,
                     recurrent_dropout=dropout,
                     name='lstm'
              ),
              layers.Dense(num_locations, activation='softmax', name='output')
       ])

       # Training configuration: use Adams optimizer & cross entropy loss
       model.compile(
              optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy']
       )

       model.name = model_name

       return model



if __name__ == '__main__': 

       model = build_vanilla_RNN()

# %%
