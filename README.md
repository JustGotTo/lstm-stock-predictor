# lstm-stock-predictor
An implementation of the stock predicting neural network running on LSTM protocol. 

Hi! This was my project for internship, where the goal was to design the stock predicting model.
I first thought to use a standard sequential neural network - they can go through the same data over and over again and
will become more accurate with time. However, they had no long-term memory dependencies, meaning that the model would 
lose the important bits of data that happened long time ago. To solve that, I decided to implement the model using an
LSTM protocol, which at that moment in time was considered a state-of-the-art approach to save the contextual understanding
of the model. Model is trained on MSFT stock data took from Kaggle, and was stored locally on my device, that is why the address used contains my name in it( Hello :) )

This model has 3 main files:
1️⃣LSTM.py is the model itself. It contains every block built in separately and combined into a multi-cell block at the end,consisting of
num_layers layers of LSTMs
2️⃣Training.py is the training cycle of the model. It has 20 epochs implemented, which could be increased if needed, but I found that unnecessary, since with data given,
the model already achieved loss of 0.0008 at only the second epoch.
3️⃣Model.py contains a test run with the last 50 samples from the MSFT.csv file, to validate that the model gives away an accurate result. The test rung gave a prediction of $309 per share when actual value was $304, 
which was more than 98% accurate.
