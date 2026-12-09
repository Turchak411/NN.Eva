using System;
using System.Collections.Generic;
using System.Globalization;

namespace NN.Eva.Optimizers
{
    /// <summary>
    /// Adam, as torch.optim.Adam: for each element of a parameter with the gradient g at its step t
    /// m ← β₁·m + (1 − β₁)·g, v ← β₂·v + (1 − β₂)·g², θ ← θ − η·m̂ / (√v̂ + ε), where m̂ = m / (1 − β₁ᵗ) and
    /// v̂ = v / (1 − β₂ᵗ)
    /// </summary>
    /// <remarks>
    /// <para>
    /// The moments m and v of a parameter are created at its first step, of zeros. The count t is of each parameter:
    /// a frozen parameter keeps its moments and its count until it is trained again. So the first step of each parameter
    /// moves an element with a gradient much larger than ε by about η, in the direction against the gradient.
    /// </para>
    /// <para>
    /// The step of an element is computed in double; the moments are kept in float, as in PyTorch. So v becomes infinite,
    /// and the element stops changing, when it is beyond <see cref="float.MaxValue"/>: at once for (1 − β₂)·g² beyond it,
    /// |g| above 6·10²⁰ for β₂ = 0.999, and after some steps for a lasting |g| above √<see cref="float.MaxValue"/> ≈ 1.8·10¹⁹,
    /// because v approaches g². The clipping of the gradient (docs/GENERATIVE_PLAN.md, 4.2) prevents such gradients.
    /// </para>
    /// <para>
    /// The settings can be changed between the steps. βᵗ of the bias correction is the product of β of the steps of the
    /// parameter: with β changed it is the exact bias of the moments, (1 − Πβ)·g for a constant g, and the multiplication
    /// rounds alike on every platform, unlike <see cref="Math.Pow"/>. So the steps are the same bit for bit on .NET and
    /// .NET Framework, x64 and x86. A step allocates nothing after the first step of the same parameters.
    /// </para>
    /// </remarks>
    public sealed class Adam : IOptimizer
    {
        private const double DefaultLearningRate = 0.001;

        private readonly HashSet<Parameter> _seen = new HashSet<Parameter>();
        private readonly Dictionary<Parameter, Moments> _moments = new Dictionary<Parameter, Moments>();
        private double _learningRate;
        private double _beta1 = 0.9;
        private double _beta2 = 0.999;
        private double _epsilon = 1e-8;

        /// <summary>
        /// Adam with the settings of PyTorch: η = 0.001, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸
        /// </summary>
        public Adam()
            : this(DefaultLearningRate)
        {
        }

        /// <summary>
        /// Adam with the learning rate η and the other settings of PyTorch: β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸. Other settings
        /// are set by the properties, for example <c>new Adam(2e-4) { Beta1 = 0.5 }</c> for a GAN
        /// </summary>
        /// <param name="learningRate">The learning rate η: finite and not negative</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="learningRate"/> is negative, infinite or NaN</exception>
        public Adam(double learningRate)
        {
            _learningRate = OptimizerChecks.CheckLearningRate(learningRate, nameof(learningRate));
        }

        /// <inheritdoc/>
        public double LearningRate
        {
            get => _learningRate;
            set => _learningRate = OptimizerChecks.CheckLearningRate(value, nameof(value));
        }

        /// <summary>
        /// The decay β₁ of the first moment: from 0 to 1, without 1. 0.9 by default
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not in [0, 1)</exception>
        public double Beta1
        {
            get => _beta1;
            set => _beta1 = CheckBeta(value);
        }

        /// <summary>
        /// The decay β₂ of the second moment: from 0 to 1, without 1. 0.999 by default
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not in [0, 1)</exception>
        public double Beta2
        {
            get => _beta2;
            set => _beta2 = CheckBeta(value);
        }

        /// <summary>
        /// The term ε of the denominator: positive and finite. 10⁻⁸ by default
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is not positive and finite</exception>
        public double Epsilon
        {
            get => _epsilon;
            set
            {
                if (!(value > 0) || double.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "The epsilon of Adam must be positive and finite.");
                }

                _epsilon = value;
            }
        }

        /// <inheritdoc/>
        public void Step(IReadOnlyList<Parameter> parameters)
        {
            OptimizerChecks.CheckParameters(this, parameters, _seen, nameof(parameters));

            for (int index = 0; index < parameters.Count; index++)
            {
                Parameter parameter = parameters[index];
                if (!OptimizerChecks.IsTrained(parameter))
                {
                    continue;
                }

                if (!_moments.TryGetValue(parameter, out Moments? moments))
                {
                    moments = new Moments(parameter.Shape.ElementCount);
                    _moments.Add(parameter, moments);
                }

                Update(parameter, moments);
            }
        }

        /// <summary>
        /// The name with the settings, for example "Adam(learningRate: 0.001, beta1: 0.9, beta2: 0.999, epsilon: 1E-08)"
        /// </summary>
        public override string ToString()
        {
            return string.Format(
                CultureInfo.InvariantCulture,
                "Adam(learningRate: {0:R}, beta1: {1:R}, beta2: {2:R}, epsilon: {3:R})",
                _learningRate,
                _beta1,
                _beta2,
                _epsilon);
        }

        private static double CheckBeta(double value)
        {
            if (!(value >= 0 && value < 1))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The beta of Adam must be from 0 to 1, without 1.");
            }

            // -0 == 0: the assignment makes it +0
            return value == 0 ? 0 : value;
        }

        private void Update(Parameter parameter, Moments moments)
        {
            double beta1 = _beta1;
            double beta2 = _beta2;
            double epsilon = _epsilon;
            moments.FirstPower *= beta1;
            moments.SecondPower *= beta2;
            // θ − η·m̂ / (√v̂ + ε) = θ − (η / (1 − β₁ᵗ))·m / (√v / √(1 − β₂ᵗ) + ε), as in PyTorch
            double stepSize = _learningRate / (1 - moments.FirstPower);
            double secondCorrection = Math.Sqrt(1 - moments.SecondPower);

            Span<float> value = parameter.Value.Data;
            ReadOnlySpan<float> gradient = parameter.Gradient.Data;
            Span<float> first = moments.First;
            Span<float> second = moments.Second;
            for (int i = 0; i < value.Length; i++)
            {
                double g = gradient[i];
                double m = beta1 * first[i] + (1 - beta1) * g;
                double v = beta2 * second[i] + (1 - beta2) * g * g;
                first[i] = (float)m;
                second[i] = (float)v;
                value[i] = (float)(value[i] - stepSize * m / (Math.Sqrt(v) / secondCorrection + epsilon));
            }
        }

        /// <summary>
        /// The moments of one parameter and the products of β₁ and β₂ of its steps: β₁ᵗ and β₂ᵗ for constant β
        /// </summary>
        private sealed class Moments
        {
            public Moments(int length)
            {
                First = new float[length];
                Second = new float[length];
            }

            public float[] First { get; }

            public float[] Second { get; }

            public double FirstPower { get; set; } = 1;

            public double SecondPower { get; set; } = 1;
        }
    }
}
