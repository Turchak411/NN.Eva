using System;

namespace NN.Eva
{
    /// <summary>
    /// Parameter of a layer, for example the weights or the biases: a name, a value, a gradient of the same shape and
    /// the initializer of the value
    /// </summary>
    /// <remarks>
    /// The gradient is accumulated until it is zeroed explicitly (<see cref="ZeroGradient"/>): so a parameter shared
    /// by several layers and several passes before a step of the optimizer get the sum of the gradients.
    /// A parameter initializes its value itself (<see cref="Initialize"/>), so a model initializes a parameter shared by
    /// several layers once. A parameter is not thread-safe, as <see cref="Tensor"/>
    /// </remarks>
    public sealed class Parameter
    {
        /// <summary>
        /// Trainable parameter of zeros, initialized by zeros
        /// </summary>
        /// <param name="name">Name of the parameter in its layer, for example "weights": it names the parameter in
        /// the saved model and in the messages</param>
        /// <param name="shape">Shape of the value and of the gradient</param>
        /// <exception cref="ArgumentNullException"><paramref name="name"/> or <paramref name="shape"/> is null</exception>
        /// <exception cref="ArgumentException"><paramref name="name"/> is empty or only white space</exception>
        public Parameter(string name, Shape shape)
            : this(name, shape, Initializer.Zeros, 1, 1)
        {
        }

        /// <summary>
        /// Parameter of zeros with its initializer: <see cref="Initialize"/> sets the value
        /// </summary>
        /// <param name="name">Name of the parameter in its layer, for example "weights": it names the parameter in
        /// the saved model and in the messages</param>
        /// <param name="shape">Shape of the value and of the gradient</param>
        /// <param name="initializer">Initializer of the value</param>
        /// <param name="fanIn">Number of the inputs of a neuron, for the initializer: the layer knows it</param>
        /// <param name="fanOut">Number of the outputs of an input, for the initializer: the layer knows it</param>
        /// <param name="trainable">False for a buffer that the layer computes itself, for example a running mean:
        /// it is saved with the model, but it has no gradient and the optimizers do not change it</param>
        /// <exception cref="ArgumentNullException"><paramref name="name"/>, <paramref name="shape"/> or
        /// <paramref name="initializer"/> is null</exception>
        /// <exception cref="ArgumentException"><paramref name="name"/> is empty or only white space</exception>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="fanIn"/> or <paramref name="fanOut"/> is not positive</exception>
        public Parameter(string name, Shape shape, Initializer initializer, int fanIn, int fanOut, bool trainable = true)
        {
            if (name == null)
            {
                throw new ArgumentNullException(nameof(name));
            }

            if (string.IsNullOrWhiteSpace(name))
            {
                throw new ArgumentException("The name of a parameter must not be empty.", nameof(name));
            }

            if (shape == null)
            {
                throw new ArgumentNullException(nameof(shape));
            }

            if (initializer == null)
            {
                throw new ArgumentNullException(nameof(initializer));
            }

            if (fanIn <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(fanIn), fanIn, "Fan-in must be positive.");
            }

            if (fanOut <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(fanOut), fanOut, "Fan-out must be positive.");
            }

            Name = name;
            Initializer = initializer;
            FanIn = fanIn;
            FanOut = fanOut;
            Trainable = trainable;
            Value = new Tensor(shape);
            Gradient = new Tensor(shape);
        }

        /// <summary>
        /// Name of the parameter in its layer
        /// </summary>
        public string Name { get; }

        /// <summary>
        /// Shape of the value and of the gradient
        /// </summary>
        public Shape Shape => Value.Shape;

        /// <summary>
        /// Value: the weights or the biases
        /// </summary>
        public Tensor Value { get; }

        /// <summary>
        /// Gradient of the loss by the value, accumulated since the last <see cref="ZeroGradient"/>
        /// </summary>
        public Tensor Gradient { get; }

        /// <summary>
        /// Initializer of the value
        /// </summary>
        public Initializer Initializer { get; }

        /// <summary>
        /// Fan-in for the initializer
        /// </summary>
        public int FanIn { get; }

        /// <summary>
        /// Fan-out for the initializer
        /// </summary>
        public int FanOut { get; }

        /// <summary>
        /// False for a buffer that the layer computes itself, for example a running mean of a normalization:
        /// the pass computes no gradient of it, and the optimizers do not change it. It is saved with the model
        /// </summary>
        public bool Trainable { get; }

        /// <summary>
        /// A frozen parameter is not trained: the pass does not accumulate its gradient, and the optimizers and the clipping
        /// of the gradient skip it. The gradient by the input of its layer is still computed. For example,
        /// the discriminator of a GAN is frozen during the step of the generator. False by default
        /// </summary>
        /// <remarks>
        /// The flag itself changes nothing: the pass, the optimizers and the clipping check it. The pass gives
        /// <see cref="Layers.ILayer.Backward"/> no gradient of a frozen parameter, so a layer does not check the flag;
        /// a direct call of <see cref="Layers.ILayer.Backward"/> with <see cref="Gradient"/> adds to it.
        /// Freezing does not clear the gradient accumulated before: call <see cref="ZeroGradient"/>, or it is applied
        /// after unfreezing
        /// </remarks>
        public bool Frozen { get; set; }

        /// <summary>
        /// Sets the value by <see cref="Initializer"/> with <see cref="FanIn"/> and <see cref="FanOut"/>. Zeros and
        /// a constant take no numbers from <paramref name="random"/>
        /// </summary>
        /// <param name="random">Generator of the random values</param>
        /// <exception cref="ArgumentNullException"><paramref name="random"/> is null</exception>
        public void Initialize(RandomGenerator random)
        {
            Initializer.Initialize(Value, FanIn, FanOut, random);
        }

        /// <summary>
        /// Sets the gradient to zero. Allocates nothing
        /// </summary>
        public void ZeroGradient()
        {
            Gradient.Clear();
        }

        /// <summary>
        /// The name and the shape, for example "weights [128, 784]", with " (not trainable)" for a buffer and
        /// " (frozen)" for a frozen parameter
        /// </summary>
        public override string ToString()
        {
            string text = $"{Name} {Shape}";
            if (!Trainable)
            {
                text += " (not trainable)";
            }

            return Frozen ? text + " (frozen)" : text;
        }
    }
}
