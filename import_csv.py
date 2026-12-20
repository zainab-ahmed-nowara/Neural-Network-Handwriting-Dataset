import csv
import re
from pathlib import Path

IMAGES_DIR = Path("images")
OUTPUT_CSV = "dataset.csv"

PARAGRAPHS = {
    "p01": "An artificial neural network is a computational model inspired by the way the human brain processes information. It consists of interconnected neurons arranged in layers, where each connection has an adjustable weight. Every neuron receives input values, combines them with weights and a bias, and applies an activation function. The resulting output is then passed to the next layer.",
    "p02": "A biological neuron receives signals from other neurons and produces an electrical response when the combined signals are strong enough. An artificial neuron follows a simplified mathematical idea. It takes several numerical inputs, multiplies each input by its corresponding weight, adds a bias, and sends the result through an activation function to produce its output.",
    "p03": "A feed forward neural network usually contains an input layer, one or more hidden layers, and an output layer. The input layer receives the features of a training example, while hidden layers process information through weighted connections. Finally, the output layer produces a prediction, such as a class label or a numerical value. Hidden layer sizes depend on the complexity of the problem.",
    "p04": "During forward propagation, input data moves through the network one layer at a time. Each neuron calculates a weighted sum, adds its bias, and applies an activation function. The output of one layer becomes the input of the following layer. This process continues until the network generates its final prediction at the output layer. The network does not change its parameters during this forward calculation.",
    "p05": "Weights and biases are the parameters that a neural network learns during training. A weight determines how strongly one input affects a neuron, while a bias shifts the neuron's weighted sum before activation. The network starts with initial parameter values and gradually adjusts them to reduce prediction errors on the training data. These learned values determine how information flows through the network.",
    "p06": "An activation function determines how a neuron transforms its input into an output. It introduces non-linearity, allowing a neural network to learn complex relationships instead of behaving like a simple linear model. Common choices include sigmoid, hyperbolic tangent, and ReLU. The choice of activation function can affect both learning speed and model performance. A network can use different activation functions in different layers.",
    "p07": "The sigmoid function maps any real-valued input to a value between zero and one. Because its output can be interpreted as a probability, it is often used in the output layer of binary classification networks. However, for very large positive or negative inputs, its derivative becomes small, which may slow down learning. This behavior is known as the vanishing gradient problem.",
    "p08": "The Rectified Linear Unit, usually called ReLU, returns zero when its input is negative and returns the input itself when it is positive. This simple operation is efficient to compute and is widely used in hidden layers. ReLU can help reduce the vanishing gradient problem, although some neurons may stop learning when their outputs remain zero.",
    "p09": "The output layer produces the final result of a neural network, and its design depends on the task. A regression model may use one neuron to predict a continuous value. A binary classifier may use a sigmoid output, while a multiclass classifier often uses several output neurons with a softmax function to represent class probabilities. The final values depend on the task requirements.",
    "p10": "A loss function measures the difference between a network's prediction and the correct target. During training, the model attempts to minimize this value by changing its weights and biases. Mean Squared Error is commonly used for regression, whereas cross entropy is widely used for classification. The selected loss function should match the learning task. A lower loss generally indicates predictions closer to the targets.",
    "p11": "Training a neural network requires repeating a sequence of computational steps over the available examples. The model first performs forward propagation to produce predictions, then calculates the loss by comparing predictions with target values. Backpropagation computes gradients, and an optimizer uses these gradients to update the model parameters for the next iteration. These steps are repeated for many batches and epochs until training is complete.",
    "p12": "Backpropagation is an algorithm that calculates how the loss changes with respect to each weight and bias in a neural network. It begins with the error at the output layer and propagates information backward through the hidden layers. The resulting gradients indicate how each parameter should change to reduce the prediction error. The algorithm relies on the chain rule from differential calculus.",
    "p13": "The chain rule is essential for calculating gradients in a neural network with several connected operations. It expresses the derivative of a composite function as a product of local derivatives. During backpropagation, the chain rule allows the network to trace how a small change in one weight affects the final loss. This makes it possible to train networks even when they contain many layers.",
    "p14": "At the output layer, backpropagation starts by comparing the predicted value with the target value. The difference contributes to the error signal, which is combined with the derivative of the output activation function. This calculation produces the output layer gradient and provides the information needed to update its weights and biases. The same process is applied to every output neuron in the network.",
    "p15": "The error at a hidden layer depends on the errors in the layer that follows it. Backpropagation uses the connecting weights to send error information toward earlier layers, then multiplies it by the derivative of the hidden activation function. This calculation estimates how strongly each hidden neuron contributed to the final loss. The gradients are then used to adjust the weights connected to that neuron.",
    "p16": "Gradient descent is an optimization method that updates model parameters in the direction that reduces the loss. It uses the gradient to determine which direction increases the loss most quickly, then moves the weights in the opposite direction. Repeating these updates can gradually improve the network's predictions on the training examples. The process continues until a stopping condition or training limit is reached.",
    "p17": "The learning rate controls the size of each parameter update during gradient descent. If the learning rate is too large, the loss may fluctuate or increase instead of decreasing. If it is too small, training may progress very slowly. Choosing a suitable learning rate is therefore important for stable and efficient neural network training. It is often selected through experiments on a validation dataset.",
    "p18": "An epoch is one complete pass through all examples in the training dataset. In mini-batch training, the examples are divided into smaller groups, and the model updates its parameters after processing each group. Batch size affects memory use, training speed, and the noise in gradient estimates, so it is an important training setting. The model usually processes every mini-batch once during each epoch.",
    "p19": "Overfitting happens when a neural network performs very well on its training examples but fails to generalize to new data. The model may learn noise or details that are specific to the training set. Techniques such as dropout, regularization, data augmentation, and early stopping can help improve performance on unseen examples. A separate validation dataset can reveal when overfitting begins.",
    "p20": "Weight initialization sets the starting values of the parameters before a neural network begins training. Poor initial values can make activations or gradients become extremely large or very small across layers. Xavier and He initialization are common methods designed to maintain suitable signal magnitudes and support more stable learning in deep networks. Good initialization does not guarantee success, but it provides a useful starting point.",
}

if not IMAGES_DIR.exists():
    raise FileNotFoundError(f"Folder not found: {IMAGES_DIR.resolve()}")

# يقبل أرقاماً أو بادئة بسيطة قبل p مثل 01p01 أو s01p01
img_pattern = re.compile(r"^(?P<person>[A-Za-z0-9_-]+?)p(?P<para>\d{1,2})$", re.IGNORECASE)
allowed_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

rows = []
unmatched = []

for img_path in sorted(IMAGES_DIR.rglob("*")):
    if not img_path.is_file() or img_path.suffix.lower() not in allowed_exts:
        continue

    m = img_pattern.match(img_path.stem)
    if not m:
        unmatched.append(str(img_path.relative_to(IMAGES_DIR)))
        continue

    person_id = m.group("person")
    para_key = f"p{int(m.group('para')):02d}"

    if para_key not in PARAGRAPHS:
        unmatched.append(str(img_path.relative_to(IMAGES_DIR)))
        continue

    rows.append([
        str(img_path.relative_to(IMAGES_DIR)),
        person_id,
        para_key.upper(),
        PARAGRAPHS[para_key],
    ])

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["image_name", "person_id", "paragraph_id", "text"])
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {OUTPUT_CSV}")
if unmatched:
    print(f"Unmatched ({len(unmatched)}):", unmatched[:10])