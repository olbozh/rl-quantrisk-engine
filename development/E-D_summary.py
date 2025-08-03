from keras.models import load_model

# Load the model
model = load_model("model_test.h5")

# Print the summary
model.summary()
