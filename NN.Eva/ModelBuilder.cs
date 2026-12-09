using System;
using NN.Eva.Layers;

namespace NN.Eva
{
    /// <summary>
    /// A model as a chain of layers over the graph (<see cref="Graph"/>): each layer is called on the output of the previous one
    /// </summary>
    /// <remarks>
    /// <code>
    /// Model model = new ModelBuilder(inputSize: 10)
    ///     .Dense(40, Activation.Tanh)
    ///     .Dense(1)
    ///     .Build(seed: 42);
    /// </code>
    /// The methods add the layers to the builder and return it. A layer is called at once, so a wrong shape throws at its
    /// method, and the builder does not change then. A builder makes one model: after <see cref="Build"/> it takes no
    /// layers and does not build again, because a second model over the same layers would initialize them again and
    /// erase the values of the first one
    /// </remarks>
    public sealed class ModelBuilder
    {
        private readonly Node _input;
        private Node _output;
        private bool _built;

        /// <summary>
        /// A chain for examples that are vectors of <paramref name="inputSize"/> numbers
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="inputSize"/> is not positive</exception>
        public ModelBuilder(int inputSize)
        {
            if (inputSize <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(inputSize), inputSize, "The size of the input must be positive.");
            }

            _input = Graph.Input(new Shape(inputSize));
            _output = _input;
        }

        /// <summary>
        /// A chain for examples of the shape <paramref name="inputShape"/>, without the batch
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="inputShape"/> is null</exception>
        public ModelBuilder(Shape inputShape)
        {
            _input = Graph.Input(inputShape ?? throw new ArgumentNullException(nameof(inputShape)));
            _output = _input;
        }

        /// <summary>
        /// The shape of one example at the end of the chain: the shape of the output of the last layer
        /// </summary>
        public Shape OutputShape => _output.Shape;

        /// <summary>
        /// A dense layer without an activation, with the initializers of <see cref="Layers.Dense"/> by default
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="units"/> is not positive</exception>
        /// <exception cref="ArgumentException">The chain ends with a number (<see cref="Shape.Scalar"/>)</exception>
        /// <exception cref="InvalidOperationException">The model is built</exception>
        public ModelBuilder Dense(int units)
        {
            return Append(new Layers.Dense(units));
        }

        /// <summary>
        /// A dense layer and its activation: two nodes. <see cref="Activation.Linear"/> adds no node: it changes nothing.
        /// The weights are initialized by <see cref="Initializer.XavierUniform()"/> whatever the activation is, as in Keras;
        /// for ReLU, He is given explicitly by <see cref="Dense(int, Activation, Initializer)"/>
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="activation"/> is null</exception>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="units"/> is not positive</exception>
        /// <exception cref="ArgumentException">The chain ends with a number (<see cref="Shape.Scalar"/>)</exception>
        /// <exception cref="InvalidOperationException">The model is built</exception>
        public ModelBuilder Dense(int units, Activation activation)
        {
            return Dense(units, activation, Initializer.XavierUniform());
        }

        /// <summary>
        /// A dense layer with the initializer of the weights and its activation: two nodes, or one for
        /// <see cref="Activation.Linear"/>. The biases are zeros
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="activation"/> or <paramref name="weightInitializer"/> is null</exception>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="units"/> is not positive</exception>
        /// <exception cref="ArgumentException">The chain ends with a number (<see cref="Shape.Scalar"/>)</exception>
        /// <exception cref="InvalidOperationException">The model is built</exception>
        public ModelBuilder Dense(int units, Activation activation, Initializer weightInitializer)
        {
            CheckNotBuilt();
            if (activation == null)
            {
                throw new ArgumentNullException(nameof(activation));
            }

            if (weightInitializer == null)
            {
                throw new ArgumentNullException(nameof(weightInitializer));
            }

            // Both calls first, then the change: a failed call leaves the builder as it was
            Node output = new Layers.Dense(units, weightInitializer).Call(_output);
            if (!ReferenceEquals(activation, Activation.Linear))
            {
                output = activation.Call(output);
            }

            _output = output;
            return this;
        }

        /// <summary>
        /// Any layer with one input, for example an activation or a layer of the user
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="layer"/> is null</exception>
        /// <exception cref="ArgumentException">The layer does not take the output of the chain: the exception of
        /// <see cref="ILayer.Build"/></exception>
        /// <exception cref="InvalidOperationException">The model is built</exception>
        public ModelBuilder Append(ILayer layer)
        {
            CheckNotBuilt();
            _output = layer.Call(_output);
            return this;
        }

        /// <summary>
        /// The model of the chain with the parameters initialized from <paramref name="seed"/>. A builder builds once
        /// </summary>
        /// <param name="seed">The seed of the initialization: the same seed gives the same values</param>
        /// <exception cref="InvalidOperationException">The chain has no layers, or the model is built</exception>
        public Model Build(long seed)
        {
            CheckNotBuilt();
            if (_output.IsInput)
            {
                throw new InvalidOperationException("The chain has no layers: add one before Build.");
            }

            Model model = Model.Create(_input, _output, seed);
            _built = true;
            return model;
        }

        private void CheckNotBuilt()
        {
            if (_built)
            {
                throw new InvalidOperationException("The model of the chain is built: a builder makes one model.");
            }
        }
    }
}
