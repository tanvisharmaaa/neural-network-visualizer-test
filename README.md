# NeuroViz

An interactive web application for visualizing neural network training with real-time animations of forward and backward propagation.

## Features

- Interactive neural network visualization
- Real-time training animations
- Support for different activation functions (sigmoid, ReLU, tanh)
- Classification and regression problem types
- CSV and JSON dataset upload
- Training metrics visualization
- Adjustable animation speed and zoom
- Epoch-by-epoch training and validation metrics with CSV export
- Layer-by-layer replay of weights captured before and after training on an epoch

## Follow a training replay

Iris loads by default. Select **Start training** and follow the phase caption above the graph. The green pulses show a forward pass using the starting weights. During the backward replay, red pulses reveal the recorded end-of-epoch weights. Open **Weight changes** to inspect the before, after, and difference for each connection.

## Live Demo

The application is deployed on GitHub Pages: [https://neuroviz.org](https://neuroviz.org)


## Technologies Used

- React 19
- TypeScript
- TensorFlow.js
- Vite
- Chart.js
- Papa Parse

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the [MIT License](LICENSE).
