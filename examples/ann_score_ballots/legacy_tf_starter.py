# LEGACY REFERENCE — 2022 TensorFlow/Keras sketch, rescued from branch `machine_learning`.
# Score ballots only, hard-coded architecture, does not run against the current
# package layout without edits. Superseded by docs/ann-score-ballot-voting.md.

"""
Train a neural network to find the utilitarian winner from score ballots.

Created on Fri Nov 25 22:05:45 2022
"""
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from elsim.methods import utility_winner
from elsim.elections import random_utilities
from elsim.elections import normal_electorate, normed_dist_utilities
from elsim.strategies import honest_normed_scores
from elsim.strategies import approval_optimal

"""
Create a model with a given number of voters and candidates
input layer is n_voters * n_cands.
    It can have a shape, right?  So it's actually (n_voters, n_cands)
    yes.  that matches other functions
    random_utilities(4, 3)
    Out[8]:
    array([[0.97913558, 0.04166682, 0.37174959],
           [0.17318614, 0.99865509, 0.21787109],
           [0.88871878, 0.91428207, 0.84073152],
           [0.78720234, 0.62107054, 0.62400826]])

    _.shape
    Out[9]: (4, 3)
hidden layer of ____ neurons
    n_cands hidden layer should be sufficient for honest voters? it will just
    converge to a per-candidate sum?
relu activation function
output layer of size n_cands
so it's a classification network

only goal is to find the correct UW.  So the training data is in the form:

input layer of 4 voters, 3 candidates:
    [0, 5, 1]
    [1, 2, 3]
    [0, 5, 2]
    [5, 1, 0]

then UW is candidate 1, which means output should be
    [0, 1, 0]

and a classification network's actual output will give the probability that it
thinks a given candidate is the UW.

So output layer may need a softargmax or something like that?
binary cross-entropy metric?
and
log loss function?

then generate spatial model elections with that number of voters and candidates
then train the network thoroughly.
save the weights

then I can run SUE simulations on the saved network.  using model.predict

make a script first:
"""

n_voters = 201
n_cands_list = (2, 3, 4, 5, 6, 7)
n_cands = 7
corr = 0.5
D = 2
disp = 1.0

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(n_voters, n_cands)),
    tf.keras.layers.Dense(128, activation='tanh', use_bias=True),
    tf.keras.layers.Dense(n_cands, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Print summary and generate block diagram of network
print(model.summary())
# tf.keras.utils.plot_model(model, to_file='model.png', show_shapes=True)

# Generate training data
train_size = 16384
# https://stackoverflow.com/a/63424921/125507
train_elections = np.empty((train_size, n_voters, n_cands),
                           dtype=tf.keras.backend.floatx())
train_winners = np.empty((train_size, n_cands),
                         dtype=tf.keras.backend.floatx())
for n in range(train_size):
    """
    Weber's simulations use random utilities and sum them.
    Merrill's simulations use spatial utilities and normalize then sum them.
    I'm not sure the proper way to generate "true" utilities for a spatial
    model, so I will use random utilities first. The normed scores means that a
    simple additive model won't be 100% accurate, though.
    """
    # utilities = random_utilities(n_voters, n_cands)
    v, c = normal_electorate(n_voters, n_cands, dims=D, corr=corr,
                             disp=disp)
    utilities = normed_dist_utilities(v, c)
    # score_ballots = honest_normed_scores(utilities, 5)
    score_ballots = approval_optimal(utilities)
    train_elections[n] = score_ballots

    # Find the social utility winner and accumulate utilities
    UW = utility_winner(utilities)
    one_hot = np.zeros(n_cands)
    one_hot[UW] = 1
    train_winners[n] = one_hot

model.fit(train_elections,
          train_winners,
          # batch_size=4,
          epochs=25,
          validation_split=0.1,
          verbose=2)

# u = [[0, 0, 0],
#      [2, 3, 1],
#      [3, 2, 1],
#      [5, 4, 3]]

# print(f'Should be 1 0 0: {model.predict([u])}')

# out = []
# xx = np.linspace(0, 5, 100)
# for x in xx:
#     u = [[x, 5, 5],
#          [5, 5, 5],
#          [5, 5, 5],
#          [5, 5, 5]]

#     out.append(model.predict([u]))

# out = np.asarray(out).T

# plt.plot(xx, out[:, 0][0], label='Cand 0')
# plt.plot(xx, out[:, 0][1], label='Cand 1')
# plt.plot(xx, out[:, 0][2], label='Cand 2')
# plt.legend()
