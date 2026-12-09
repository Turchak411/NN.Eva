using System;

namespace NN.Eva
{
    /// <summary>
    /// Trainable parameter of a layer, for example the weights or the biases: a name, a value and a gradient of the same shape
    /// </summary>
    /// <remarks>
    /// The gradient is accumulated until it is zeroed explicitly (<see cref="ZeroGradient"/>): so a parameter shared
    /// by several layers and several passes before a step of the optimizer get the sum of the gradients.
    /// A parameter is not thread-safe, as <see cref="Tensor"/>
    /// </remarks>
    public sealed class Parameter
    {
        /// <summary>
        /// Parameter of zeros: the value and the gradient. The value is set by an <see cref="Initializer"/>
        /// </summary>
        /// <param name="name">Name of the parameter in its layer, for example "weights": it names the parameter in
        /// the saved model and in the messages</param>
        /// <param name="shape">Shape of the value and of the gradient</param>
        /// <exception cref="ArgumentNullException"><paramref name="name"/> or <paramref name="shape"/> is null</exception>
        /// <exception cref="ArgumentException"><paramref name="name"/> is empty or only white space</exception>
        public Parameter(string name, Shape shape)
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

            Name = name;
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
        /// A frozen parameter is not trained: its gradient is not accumulated, and the optimizers and the clipping
        /// of the gradient skip it. The gradient by the input of its layer is still computed. For example,
        /// the discriminator of a GAN is frozen during the step of the generator. False by default
        /// </summary>
        /// <remarks>
        /// The flag itself changes nothing: the pass, the optimizers and the clipping check it. The pass gives
        /// <see cref="Layers.ILayer.Backward"/> no gradient of a frozen parameter, so a layer does not check the flag.
        /// Freezing does not clear the gradient accumulated before: call <see cref="ZeroGradient"/>, or it is applied
        /// after unfreezing
        /// </remarks>
        public bool Frozen { get; set; }

        /// <summary>
        /// Sets the gradient to zero. Allocates nothing
        /// </summary>
        public void ZeroGradient()
        {
            Gradient.Clear();
        }

        /// <summary>
        /// The name and the shape, for example "weights [128, 784]", and " (frozen)" for a frozen parameter
        /// </summary>
        public override string ToString()
        {
            return Frozen ? $"{Name} {Shape} (frozen)" : $"{Name} {Shape}";
        }
    }
}
