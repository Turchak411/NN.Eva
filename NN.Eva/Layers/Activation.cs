using System;
using System.Collections.Generic;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Activation function: a layer without parameters with the output of the shape of the input. Element-wise:
    /// <see cref="Linear"/>, <see cref="Sigmoid"/>, <see cref="Tanh"/>, <see cref="Relu"/>, <see cref="LeakyRelu"/>,
    /// <see cref="Elu()"/>, <see cref="Gelu()"/>, <see cref="Silu"/>; over the last dimension: <see cref="Softmax"/>
    /// </summary>
    /// <remarks>
    /// <para>
    /// The input has the batch as the first dimension: <c>[batch, ...]</c>, and <c>[batch]</c> for examples that are
    /// numbers (<see cref="Shape.Scalar"/>); <see cref="Softmax"/> needs the rank at least 2.
    /// The layer has no parameters and keeps nothing: <see cref="Build"/> only checks the input and returns its shape,
    /// and it may be skipped. So one instance serves any number of nodes and models, also in several threads at once.
    /// The forward and the backward passes allocate nothing.
    /// </para>
    /// <para>
    /// The functions are stable: the sigmoid, SiLU and GELU do not overflow for large |x|, the softmax subtracts
    /// the maximum of the row. Finite inputs give finite outputs, and gradients by the output up to
    /// float.MaxValue / 2 in absolute value give finite gradients by the input, when the slope of LeakyReLU and α
    /// of ELU are in [−1, 1]: the derivatives are at most 1.13 in absolute value. Larger settings multiply
    /// the values near float.MaxValue to infinity.
    /// </para>
    /// <para>
    /// NaN in the input gives NaN in the output and in the gradient by the input, also for ReLU and LeakyReLU:
    /// a divergence is not masked by zeros. PyTorch passes the gradient of ReLU and LeakyReLU through NaN.
    /// Only <see cref="Linear"/>, whose derivative does not depend on the input, passes the gradient as it is.
    /// </para>
    /// <para>
    /// The functions without settings are properties. The functions with settings, and the ones which may get settings
    /// in later versions, are methods: so overloads can be added without breaking the code of the users, as for
    /// <see cref="Initializer.HeUniform()"/>.
    /// </para>
    /// </remarks>
    public abstract partial class Activation : ILayer
    {
        private static readonly IReadOnlyList<Parameter> NoParameters = Array.AsReadOnly(Array.Empty<Parameter>());
        private static readonly Activation EluInstance = new EluActivation(1);
        private static readonly Activation GeluInstance = new GeluActivation();
        private static readonly Activation GeluTanhInstance = new GeluTanhActivation();
        private static readonly Activation SoftmaxInstance = new SoftmaxActivation();

        /// <summary>
        /// Only the activations of the library
        /// </summary>
        private protected Activation()
        {
        }

        /// <summary>
        /// The identity y = x: for example the output of a regression or the logits
        /// </summary>
        public static Activation Linear { get; } = new LinearActivation();

        /// <summary>
        /// The sigmoid y = 1 / (1 + e⁻ˣ), in (0, 1)
        /// </summary>
        public static Activation Sigmoid { get; } = new SigmoidActivation();

        /// <summary>
        /// The hyperbolic tangent, in (−1, 1)
        /// </summary>
        public static Activation Tanh { get; } = new TanhActivation();

        /// <summary>
        /// ReLU: y = max(x, 0). The derivative at 0 is 0, as in PyTorch
        /// </summary>
        public static Activation Relu { get; } = new ReluActivation();

        /// <summary>
        /// SiLU (swish): y = x·σ(x), for example in the denoisers of diffusion models
        /// </summary>
        public static Activation Silu { get; } = new SiluActivation();

        /// <summary>
        /// LeakyReLU: y = x for x &gt; 0, otherwise <paramref name="negativeSlope"/>·x. The derivative at 0 is
        /// <paramref name="negativeSlope"/>, as in PyTorch. The slope has no default: it differs between the libraries,
        /// for example 0.01 in PyTorch and 0.2 in the discriminators of GANs. For the weights before it —
        /// <see cref="Initializer.HeUniform(float)"/> with the same slope
        /// </summary>
        /// <param name="negativeSlope">Slope for x ≤ 0, for example 0.2f; −0 is taken as 0</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="negativeSlope"/> is not finite</exception>
        public static Activation LeakyRelu(float negativeSlope)
        {
            return new LeakyReluActivation(SettingChecks.CheckFinite(negativeSlope, nameof(negativeSlope), "The negative slope"));
        }

        /// <summary>
        /// ELU with α = 1: y = x for x &gt; 0, otherwise eˣ − 1
        /// </summary>
        public static Activation Elu()
        {
            return EluInstance;
        }

        /// <summary>
        /// ELU: y = x for x &gt; 0, otherwise α·(eˣ − 1)
        /// </summary>
        /// <remarks>α = 1 gives the instance of <see cref="Elu()"/>; −0 is taken as 0</remarks>
        /// <param name="alpha">The value of saturation for x → −∞ is −α</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="alpha"/> is not finite</exception>
        public static Activation Elu(float alpha)
        {
            alpha = SettingChecks.CheckFinite(alpha, nameof(alpha), "Alpha");
            return alpha == 1 ? EluInstance : new EluActivation(alpha);
        }

        /// <summary>
        /// Exact GELU: y = x·Φ(x), Φ — the distribution function of the standard normal distribution,
        /// as nn.GELU() of PyTorch
        /// </summary>
        public static Activation Gelu()
        {
            return GeluInstance;
        }

        /// <summary>
        /// GELU, exact or approximated by tanh
        /// </summary>
        /// <param name="approximation"><see cref="GeluApproximation.None"/> — exact, <see cref="GeluApproximation.Tanh"/> —
        /// the approximation of GPT-2</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="approximation"/> is not a value of
        /// <see cref="GeluApproximation"/></exception>
        public static Activation Gelu(GeluApproximation approximation)
        {
            switch (approximation)
            {
                case GeluApproximation.None:
                    return GeluInstance;
                case GeluApproximation.Tanh:
                    return GeluTanhInstance;
                default:
                    throw new ArgumentOutOfRangeException(nameof(approximation), approximation, "Unknown approximation of GELU.");
            }
        }

        /// <summary>
        /// Softmax over the last dimension: yᵢ = e^xᵢ / Σⱼ e^xⱼ, each row of the last dimension sums to 1.
        /// Stable: the maximum of the row is subtracted first; the sum is in double. A row of the input may contain
        /// −∞ (a masked position), but not only −∞. To train a classifier, the cross-entropy by logits is more accurate
        /// than the softmax and a loss after it
        /// </summary>
        public static Activation Softmax()
        {
            return SoftmaxInstance;
        }

        /// <summary>
        /// None: the layer has no parameters
        /// </summary>
        public IReadOnlyList<Parameter> Parameters => NoParameters;

        /// <inheritdoc/>
        /// <remarks>
        /// One input of any shape, also <see cref="Shape.Scalar"/> for the element-wise functions; <see cref="Softmax"/>
        /// needs a dimension. The output has the same shape. The layer does not change: Build only checks
        /// </remarks>
        public Shape Build(IReadOnlyList<Shape> inputShapes)
        {
            Shape inputShape = LayerChecks.GetSingleInput(this, inputShapes, nameof(inputShapes));
            if (OverLastDimension && inputShape.Rank == 0)
            {
                throw new ArgumentException(
                    $"{this} works over the last dimension of an example; the example is a number {inputShape}.", nameof(inputShapes));
            }

            return inputShape;
        }

        /// <inheritdoc/>
        /// <returns>Null: the layer keeps no state</returns>
        /// <remarks>The layer need not be built</remarks>
        public LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize)
        {
            Build(inputShapes);
            if (batchSize <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "The size of a batch must be positive.");
            }

            return null;
        }

        /// <inheritdoc/>
        /// <remarks>The layer need not be built</remarks>
        public void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
        {
            Tensor input = LayerChecks.GetSingleInput(this, inputs, nameof(inputs));
            if (output == null)
            {
                throw new ArgumentNullException(nameof(output));
            }

            if (context == null)
            {
                throw new ArgumentNullException(nameof(context));
            }

            CheckShapes(input, output, nameof(inputs), nameof(output));
            LayerChecks.CheckDisjoint(this, output, input, "the output", "the input", nameof(output));

            Compute(input.Data, output.Data, LastDimension(input));
        }

        /// <inheritdoc/>
        /// <remarks>The layer need not be built. The list of the gradients by the parameters is empty</remarks>
        public void Backward(
            IReadOnlyList<Tensor> inputs,
            Tensor output,
            Tensor outputGradient,
            IReadOnlyList<Tensor?> inputGradients,
            IReadOnlyList<Tensor?> parameterGradients,
            LayerState? state,
            PassContext context)
        {
            Tensor input = LayerChecks.GetSingleInput(this, inputs, nameof(inputs));
            if (output == null)
            {
                throw new ArgumentNullException(nameof(output));
            }

            if (outputGradient == null)
            {
                throw new ArgumentNullException(nameof(outputGradient));
            }

            if (inputGradients == null)
            {
                throw new ArgumentNullException(nameof(inputGradients));
            }

            if (parameterGradients == null)
            {
                throw new ArgumentNullException(nameof(parameterGradients));
            }

            if (context == null)
            {
                throw new ArgumentNullException(nameof(context));
            }

            CheckShapes(input, output, nameof(inputs), nameof(output));
            if (outputGradient.Shape != output.Shape)
            {
                throw new ArgumentException(
                    $"The gradient by the output of {this} must have the shape of the output {output.Shape}; it is {outputGradient.Shape}.",
                    nameof(outputGradient));
            }

            LayerChecks.CheckCount(this, inputGradients.Count, 1, "gradients by the inputs", nameof(inputGradients));
            LayerChecks.CheckCount(this, parameterGradients.Count, 0, "gradients by the parameters", nameof(parameterGradients));

            Tensor? inputGradient = inputGradients[0];
            LayerChecks.CheckGradientShape(this, inputGradient, input.Shape, "the input", nameof(inputGradients));
            LayerChecks.CheckDisjoint(this, inputGradient, input, "the gradient by the input", "the input", nameof(inputGradients));
            LayerChecks.CheckDisjoint(this, inputGradient, output, "the gradient by the input", "the output", nameof(inputGradients));
            LayerChecks.CheckDisjoint(this, inputGradient, outputGradient, "the gradient by the input", "the gradient by the output", nameof(inputGradients));

            if (inputGradient != null)
            {
                ComputeGradient(input.Data, output.Data, outputGradient.Data, inputGradient.Data, LastDimension(input));
            }
        }

        /// <summary>
        /// The name, with the settings, for example "Tanh" or "LeakyRelu(0.2)"
        /// </summary>
        public abstract override string ToString();

        /// <summary>
        /// Computes the output <paramref name="y"/> by the input <paramref name="x"/> of the same length
        /// </summary>
        /// <param name="x">Input</param>
        /// <param name="y">Output, overwritten</param>
        /// <param name="rowLength">The last dimension: the length of a row for the functions over rows</param>
        private protected abstract void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength);

        /// <summary>
        /// Computes the gradient by the input: <paramref name="inputGradient"/> = ∂L/∂x by the gradient by the output
        /// </summary>
        /// <param name="x">Input of the forward pass</param>
        /// <param name="y">Output of the forward pass</param>
        /// <param name="outputGradient">∂L/∂y</param>
        /// <param name="inputGradient">∂L/∂x, overwritten</param>
        /// <param name="rowLength">The last dimension</param>
        private protected abstract void ComputeGradient(
            ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength);

        /// <summary>
        /// True for a function over the last dimension, as the softmax: it needs the rank of the input at least 2
        /// </summary>
        private protected virtual bool OverLastDimension => false;

        private static int LastDimension(Tensor tensor)
        {
            return tensor.Shape[tensor.Shape.Rank - 1];
        }

        /// <summary>
        /// Checks that the input is [batch, ...] and that the output has its shape
        /// </summary>
        private void CheckShapes(Tensor input, Tensor output, string inputName, string outputName)
        {
            if (OverLastDimension ? input.Shape.Rank < 2 : input.Shape.Rank < 1)
            {
                throw new ArgumentException(
                    OverLastDimension
                        ? $"{this} expects the input [batch, ...]: the batch first and the rank at least 2; the input is {input.Shape}."
                        : $"{this} expects the input [batch, ...]: the batch first; the input is {input.Shape}.",
                    inputName);
            }

            if (output.Shape != input.Shape)
            {
                throw new ArgumentException(
                    $"For the input {input.Shape} the output of {this} must be {input.Shape}; it is {output.Shape}.", outputName);
            }
        }
    }
}
