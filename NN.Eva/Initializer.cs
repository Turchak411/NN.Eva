using System;
using System.Globalization;

namespace NN.Eva
{
    /// <summary>
    /// Initial values of a parameter: zeros, a constant, a uniform or normal distribution, Xavier (Glorot) and He (Kaiming)
    /// </summary>
    /// <remarks>
    /// <para>
    /// Xavier and He scale the values by the fan-in and the fan-out of the parameter: how many inputs every output
    /// of the layer sums and how many outputs every input feeds. The layer passes them, because it knows the layout
    /// of its weights: for the weights [units, inputs] of a dense layer they are the inputs and the units.
    /// </para>
    /// <para>
    /// The random values come from the <see cref="RandomGenerator"/> passed in: the same seed gives the same values
    /// (<see cref="RandomGenerator"/> describes on which runtimes). The normal variants use the plain normal
    /// distribution, not the truncated one.
    /// </para>
    /// <para>
    /// Xavier and He are methods, not properties: so overloads with parameters, as the negative slope
    /// of LeakyReLU for He, are added without breaking the code of the users.
    /// </para>
    /// <para>
    /// The initializers of the library are immutable, may be shared by layers and threads and allocate nothing.
    /// A derived initializer overrides <see cref="Fill"/> and should keep these properties.
    /// </para>
    /// </remarks>
    public abstract class Initializer
    {
        private static readonly Initializer XavierUniformInstance = new ScaledInitializer("XavierUniform", uniform: true, useFanOut: true, negativeSlope: 0);
        private static readonly Initializer XavierNormalInstance = new ScaledInitializer("XavierNormal", uniform: false, useFanOut: true, negativeSlope: 0);
        private static readonly Initializer HeUniformInstance = new ScaledInitializer("HeUniform", uniform: true, useFanOut: false, negativeSlope: 0);
        private static readonly Initializer HeNormalInstance = new ScaledInitializer("HeNormal", uniform: false, useFanOut: false, negativeSlope: 0);

        /// <summary>
        /// Only the initializers of the library and the classes derived by the users
        /// </summary>
        protected Initializer()
        {
        }

        /// <summary>
        /// Zeros: the default for the biases
        /// </summary>
        public static Initializer Zeros { get; } = new ConstantInitializer(0, "Zeros");

        /// <summary>
        /// Xavier (Glorot) uniform: U(-l, l) with l = √(6 / (fanIn + fanOut)), the variance 2 / (fanIn + fanOut).
        /// For tanh, sigmoid and linear layers; the default for the weights of a dense layer
        /// </summary>
        public static Initializer XavierUniform()
        {
            return XavierUniformInstance;
        }

        /// <summary>
        /// Xavier (Glorot) normal: N(0, σ²) with σ = √(2 / (fanIn + fanOut))
        /// </summary>
        public static Initializer XavierNormal()
        {
            return XavierNormalInstance;
        }

        /// <summary>
        /// He (Kaiming) uniform: U(-l, l) with l = √(6 / fanIn), the variance 2 / fanIn. For ReLU
        /// </summary>
        public static Initializer HeUniform()
        {
            return HeUniformInstance;
        }

        /// <summary>
        /// He (Kaiming) normal: N(0, σ²) with σ = √(2 / fanIn). For ReLU
        /// </summary>
        public static Initializer HeNormal()
        {
            return HeNormalInstance;
        }

        /// <summary>
        /// He (Kaiming) uniform for LeakyReLU: U(-l, l) with l = √(6 / ((1 + a²)·fanIn)), the variance 2 / ((1 + a²)·fanIn),
        /// a — <paramref name="negativeSlope"/>, as kaiming_uniform_ of PyTorch with the nonlinearity leaky_relu.
        /// The slope 0 gives the values of <see cref="HeUniform()"/>
        /// </summary>
        /// <param name="negativeSlope">The slope of <see cref="Layers.Activation.LeakyRelu"/> after the layer; −0 is taken as 0</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="negativeSlope"/> is not finite</exception>
        public static Initializer HeUniform(float negativeSlope)
        {
            negativeSlope = CheckSlope(negativeSlope);
            return new ScaledInitializer(FormatSlope("HeUniform", negativeSlope), uniform: true, useFanOut: false, negativeSlope);
        }

        /// <summary>
        /// He (Kaiming) normal for LeakyReLU: N(0, σ²) with σ = √(2 / ((1 + a²)·fanIn)), a — <paramref name="negativeSlope"/>.
        /// The slope 0 gives the values of <see cref="HeNormal()"/>
        /// </summary>
        /// <param name="negativeSlope">The slope of <see cref="Layers.Activation.LeakyRelu"/> after the layer; −0 is taken as 0</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="negativeSlope"/> is not finite</exception>
        public static Initializer HeNormal(float negativeSlope)
        {
            negativeSlope = CheckSlope(negativeSlope);
            return new ScaledInitializer(FormatSlope("HeNormal", negativeSlope), uniform: false, useFanOut: false, negativeSlope);
        }

        /// <summary>
        /// The same value everywhere; -0 is stored as 0
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="value"/> is not finite</exception>
        public static Initializer Constant(float value)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The value must be finite.");
            }

            // -0 == 0: the assignment makes it +0, so the values and the text do not depend on the sign of zero
            if (value == 0)
            {
                value = 0;
            }

            return new ConstantInitializer(value, string.Format(CultureInfo.InvariantCulture, "Constant({0:R})", value));
        }

        /// <summary>
        /// Uniform distribution in [<paramref name="minInclusive"/>, <paramref name="maxExclusive"/>),
        /// as <see cref="RandomGenerator.FillUniform"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A bound is not finite, or <paramref name="maxExclusive"/> is not
        /// greater than <paramref name="minInclusive"/></exception>
        public static Initializer Uniform(float minInclusive, float maxExclusive)
        {
            RandomGenerator.CheckRange(minInclusive, maxExclusive);

            return new UniformInitializer(minInclusive, maxExclusive);
        }

        /// <summary>
        /// Normal distribution with the mean and the standard deviation, for example N(0, 0.02²) of GPT-2,
        /// as <see cref="RandomGenerator.FillNormal"/>: near the limits of float the values may be infinite
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The mean is not finite, or the standard deviation is negative or
        /// not finite</exception>
        public static Initializer Normal(float mean, float standardDeviation)
        {
            RandomGenerator.CheckNormal(mean, standardDeviation);

            return new NormalInitializer(mean, standardDeviation);
        }

        /// <summary>
        /// Sets the initial values of the tensor
        /// </summary>
        /// <param name="value">The value of a parameter, or a part of it</param>
        /// <param name="fanIn">How many inputs every output of the layer sums: the inputs of a dense layer</param>
        /// <param name="fanOut">How many outputs every input feeds: the units of a dense layer</param>
        /// <param name="random">Source of the random values; the initializers without them do not use it</param>
        /// <exception cref="ArgumentNullException"><paramref name="value"/> or <paramref name="random"/> is null</exception>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="fanIn"/> or <paramref name="fanOut"/> is not positive</exception>
        public void Initialize(Tensor value, int fanIn, int fanOut, RandomGenerator random)
        {
            if (value == null)
            {
                throw new ArgumentNullException(nameof(value));
            }

            if (fanIn <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(fanIn), fanIn, "The fan-in must be positive.");
            }

            if (fanOut <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(fanOut), fanOut, "The fan-out must be positive.");
            }

            if (random == null)
            {
                throw new ArgumentNullException(nameof(random));
            }

            Fill(value, fanIn, fanOut, random);
        }

        /// <summary>
        /// Sets the initial values: the arguments are checked by <see cref="Initialize"/>. The tensor, not only its data:
        /// an initializer may depend on the shape, as the orthogonal one does
        /// </summary>
        /// <param name="value">The tensor to fill</param>
        /// <param name="fanIn">Positive fan-in</param>
        /// <param name="fanOut">Positive fan-out</param>
        /// <param name="random">Source of the random values</param>
        protected abstract void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random);

        private sealed class ConstantInitializer : Initializer
        {
            private readonly float _value;
            private readonly string _name;

            public ConstantInitializer(float value, string name)
            {
                _value = value;
                _name = name;
            }

            protected override void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random)
            {
                value.Fill(_value);
            }

            public override string ToString()
            {
                return _name;
            }
        }

        private sealed class UniformInitializer : Initializer
        {
            private readonly float _minInclusive;
            private readonly float _maxExclusive;

            public UniformInitializer(float minInclusive, float maxExclusive)
            {
                _minInclusive = minInclusive;
                _maxExclusive = maxExclusive;
            }

            protected override void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random)
            {
                random.FillUniform(value.Data, _minInclusive, _maxExclusive);
            }

            public override string ToString()
            {
                return string.Format(CultureInfo.InvariantCulture, "Uniform({0:R}, {1:R})", _minInclusive, _maxExclusive);
            }
        }

        private sealed class NormalInitializer : Initializer
        {
            private readonly float _mean;
            private readonly float _standardDeviation;

            public NormalInitializer(float mean, float standardDeviation)
            {
                _mean = mean;
                _standardDeviation = standardDeviation;
            }

            protected override void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random)
            {
                random.FillNormal(value.Data, _mean, _standardDeviation);
            }

            public override string ToString()
            {
                return string.Format(CultureInfo.InvariantCulture, "Normal({0:R}, {1:R})", _mean, _standardDeviation);
            }
        }

        private static float CheckSlope(float negativeSlope)
        {
            if (float.IsNaN(negativeSlope) || float.IsInfinity(negativeSlope))
            {
                throw new ArgumentOutOfRangeException(nameof(negativeSlope), negativeSlope, "The negative slope must be finite.");
            }

            // -0 == 0: the assignment makes it +0, so the text does not depend on the sign of zero
            return negativeSlope == 0 ? 0 : negativeSlope;
        }

        private static string FormatSlope(string name, float negativeSlope)
        {
            return string.Format(CultureInfo.InvariantCulture, "{0}({1:R})", name, negativeSlope);
        }

        /// <summary>
        /// Xavier and He: the variance 2 / n, n = fanIn + fanOut (Xavier) or (1 + a²)·fanIn (He, a — the negative slope
        /// of LeakyReLU, 0 for ReLU)
        /// </summary>
        private sealed class ScaledInitializer : Initializer
        {
            private readonly string _name;
            private readonly bool _uniform;
            private readonly bool _useFanOut;
            private readonly double _slopeFactor;

            public ScaledInitializer(string name, bool uniform, bool useFanOut, float negativeSlope)
            {
                _name = name;
                _uniform = uniform;
                _useFanOut = useFanOut;
                _slopeFactor = 1 + (double)negativeSlope * negativeSlope;
            }

            protected override void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random)
            {
                // In double: the sum of the fans does not overflow, and Math.Sqrt is exact by IEEE 754,
                // so the scale is the same on every runtime. The factor of the slope 0 is exactly 1,
                // so HeUniform(0) gives the values of HeUniform()
                double n = (_useFanOut ? (double)fanIn + fanOut : fanIn) * _slopeFactor;
                if (_uniform)
                {
                    // The variance of U(-l, l) is l² / 3 = 2 / n
                    float limit = (float)Math.Sqrt(6 / n);
                    random.FillUniform(value.Data, -limit, limit);
                }
                else
                {
                    random.FillNormal(value.Data, 0, (float)Math.Sqrt(2 / n));
                }
            }

            public override string ToString()
            {
                return _name;
            }
        }
    }
}
