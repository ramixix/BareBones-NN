# Barebones Neural Networks
**Deep learning from scratch in Go — no external NN libraries.**  
Build the algorithms yourself, then use them in interactive web demos via WebAssembly.



## What is this?
This project is a **from-scratch implementation** of neural networks and convolutional networks in **Go**. Nothing here uses frameworks like TensorFlow, PyTorch, or Gorgonia — the goal is to implement the low-level pieces (neurons, layers, backprop, optimizers, convolutions, pooling) yourself and grow that into a reusable **library**, while **showcasing** it in **fun, interactive web apps**.

- **Core:** All core logic lives in Go (fully connected nets, activations, training, optimizers, and in `cnn/` — conv layers, pooling, etc.).
- **Browser:** Go is compiled to **WebAssembly** so the same code runs in the browser; the UIs are plain HTML/JS that call into the WASM module.
- **Demos:** Two main showcases:
  1. **Neural Battlefield** — place “army” units on a map, train a network to classify regions, and see decision boundaries and territories.
  2. **CNN + MNIST** — classify handwritten digits with a small CNN and preview what different layers “see.”

So: **library-quality Go code** on one side, **playful, visual apps** on the other.


## Goals
- **Implement advanced deep learning building blocks in Go** without relying on existing NN libraries.
- **Create a reusable library** (the `nn` and `cnn` packages) that could be extended or used in other projects.
- **Show usage in an interactive, fun way** so that running an HTML page is enough to “play” with the networks and see how they behave.


## Project structure

```sh
├── nn/ # Core neural network library (from scratch)
│ ├── neuron.go # Single neuron (perceptron)
│ ├── layer.go # Dense layer, multi-class
│ ├── network.go # Multi-layer MLP, backprop
│ ├── activations.go # ReLU, Sigmoid, Softmax, etc.
│ ├── training.go # Training loop, dataset helpers
│ ├── optimizer.go # SGD, Momentum, Adam
│ └── types.go # Shared types and config
├── main.go # WASM entrypoint for Neural Battlefield
├── web/ # Neural Battlefield web app
│ ├── index.html
│ ├── app.js
│ ├── main.wasm # Built from main.go
│ └── wasm_exec.js # Go WASM runtime
├── cnn/ # CNN library + MNIST demo
│ ├── cnn_network.go # CNN model
│ ├── conv_layer.go # Convolution
│ ├── pooling.go # Pooling
│ ├── tensor.go # Tensor utilities
│ ├── data/ # MNIST loading
│ ├── cmd/train/ # Train CNN (native Go)
│ ├── cmd/wasm/ # Build WASM for browser
│ └── web/ # Handwritten digits demo
│ ├── cnn.html
│ ├── cnn.js
│ └── ...
└── go.mod # Module: barebones-nn
```


## Demos
### 1. Neural Battlefield
Place “soldiers” (points) for different “countries” on a map. Train a network (single neuron, single layer, or multi-layer) to classify regions. You get:

- Decision boundaries (lines or curves).
- Colored “territories” per class.
- Choice of optimizer (None / Momentum / Adam) and training time feedback.

**How to run:**  
Build the WASM binary, then serve the `web/` folder and open `index.html` in the browser (see [Building & running](#building--running) below).

![Neural_Battlefield](screenshots/battelfield1.png)
![Neural_Battlefield](screenshots/battelfield2.png)



### 2. CNN + Handwritten Digits (MNIST)
A small convolutional network trained on MNIST, compiled to WASM so you can draw digits in the browser and see predictions. Includes a **layer preview** so you can visualize what different layers “see.”

**How to run:**  
Train the model with `cnn/cmd/train`, build the WASM with `cnn/cmd/wasm`, then serve `cnn/web/` and open `cnn.html`.

![CNN_MNIST](screenshots/cnn_mnist.png)

---

## Building & running

As already said you can simply play with it by opening html files in your browser. Neural Battelfield page is located in `web/index.html` and CNN web page is located at `cnn/web/cnn.html`.

However if you want to make changes and then run the program you need the following:

**Prerequisites:** Go 1.21+ (with WASM support), a local web server for the frontend (I used "Live Server" plugin on VsCode but you can use any web server e.g. Python `http.server`, `npx serve`, or any static server).

### Neural Battelfield
- After apply changes you need to build WASM (from repo root) run:
    - GOOS=js GOARCH=wasm go build -o web/main.wasm .  (this will compile the go code and now you can use them in your browser by simply loading the main.wasm and calling your functions)
- Serve web/ (example with Python)
    - cd web && python3 -m http.server 8080
- Open http://localhost:8080


### CNN + MNIST

- Train the model (optional, if you don't have a pre-trained one. The uploaded model is already trained and the trained weights and values are under `cnn/models/cnn_mnist.json`)
- However if you want to trian the model gain or on different dataset then apply the necessary changes and then run the main.go code under `cnn/cmd/train` :
    - cd cnn && go run ./cmd/train    

- As for go backend you can change the code and then build WASM for browser:
  - cd cnn && GOOS=js GOARCH=wasm go build -o web/main.wasm ./cmd/wasm
- Then add your newly function into web server and Serve cnn/web/
    - cd cnn/web && python3 -m http.server 8080
- Open http://localhost:8080/cnn.html

## What’s implemented (library side)
- Fully connected: Single neuron (binary), single layer (multi-class), multi-layer MLP with backpropagation.
- Activations: Step, Sigmoid, ReLU, Softmax (and derivatives where needed).
- Optimizers: Plain SGD, Momentum, Adam (usable from the Battlefield UI).
- CNN: Convolution, pooling, flatten, and a small MNIST-oriented CNN wired for training and inference.
- Data: MNIST loading in Go; Battlefield data is generated from user clicks in the browser.

### Why Go + WebAssembly?
- Go: Fast, simple dependency story, easy to read and extend. Good fit for a “barebones” library.
- WebAssembly: Same Go code runs in the browser with no separate JavaScript reimplementation. One codebase for both a future CLI/backend library and the web demos.
