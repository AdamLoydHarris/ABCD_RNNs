# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 13:44:10 2026

@author: annae
"""

import tensorflow.keras as keras
from tensorflow.keras import layers

# Control RNN: Model 0, untrained. 
# RNN parameters 
num_nodes=9    
num_back=25     # Length of history provided as input to network 
##(determines how many timesteps graidents are propaged back through during training).
batch=25     # Batch size used for traning
shape_input_neurons=(num_back,num_nodes+1)

num_LSTM_per_node=2
num_LSTM_neurons=(num_nodes+1)*num_LSTM_per_node  
num_LSTM_neurons=128 # Number of units in recurrent network.

num_output_neurons=num_nodes
learning_rate=0.001
weight_decay=0.5 ##parameter that scales how much weight minimization is taken into account when calculating loss


model_control = keras.Sequential()
model_control.add(layers.Input(shape=shape_input_neurons, name="input"))
model_control.add(layers.LSTM(num_LSTM_neurons, return_sequences=False, 
               dropout=0.1, recurrent_dropout=0.1,\
                      activation=keras.activations.softplus, name="LSTM"))
model_control.add(layers.Dense(num_output_neurons, activation=keras.activations.softplus, name="output"))

optimizer = keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=weight_decay)

model_control.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
model_control.summary()
#plot_model(model_control, show_shapes=True, show_layer_names=True)

get_rnn_state = keras.Model(inputs=model_control.input, outputs=model_control.get_layer("LSTM").output) 
get_output_state = keras.Model(inputs=model_control.input, outputs=model_control.get_layer("output").output) 

#input_single=keras.Input(shape=(10))
#get_rnn_state = keras.Model(inputs=input_single, outputs=model.get_layer("LSTM").output) 
#get_output_state = keras.Model(inputs=input_single, outputs=model.get_layer("output").output) 