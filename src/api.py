from flask import Flask
import tensorflow as tf

app = Flask(__name__)
g = tf.keras.models.load_model("../G_final.keras")

@app.route("/generate")
def generate():
    noise = tf.random.normal([1, 100])
    img = g(noise)[0].numpy()
    return "Image generated successfully"

if __name__ == "__main__":
    app.run()
