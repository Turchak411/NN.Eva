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
    /// of the layer sums and how many outputs every input feeds. The layer passes them, because they depend on the layout
    /// of its weights: for the weights [inputs, units] of a dense layer they are the inputs and the units.
    /// </para>
    /// <para>
    /// The random values come from the <see cref="RandomGenerator"/> passed in: the same seed gives the same values
    /// (<see cref="RandomGenerator"/> describes on which runtimes). The normal variants use the plain normal
    /// distribution, not the truncated one.
    /// </para>
    /// <para>The instances are immutable and may be shared by layers and threads.</para>
    /// </remarks>
    public abstract class Initializer
    {
        /// <summary>
        /// Only the initializers of the library and the classes derived by the users
        /// </summary>
        protected Initializer()
        {
        }

        /// <summary>
        /// Zeros: the default for the biases
        /// </summary>
        public static Initializer Zeros { get; } = new ConstantInitializer(0);

        /// <summary>
        /// Xavier (Glorot) uniform: U(-l, l) with l = √(6 / (fanIn + fanOut)), the variance 2 / (fanIn + fanOut).
        /// For tanh, sigmoid and linear layers; the default for the weights of a dense layer
        /// </summary>
        public static Initializer XavierUniform { get; } = new ScaledInitializer("XavierUniform", uniform: true, useFanOut: true);

        /// <summary>
        /// Xavier (Glorot) normal: N(0, σ²) with σ = √(2 / (fanIn + fanOut))
        /// </summary>
        public static Initializer XavierNormal { get; } = new ScaledInitializer("XavierNormal", uniform: false, useFanOut: true);

        /// <summary>
        /// He (Kaiming) uniform: U(-l, l) with l = √(6 / fanIn), the variance 2 / fanIn. For ReLU and its variants
        /// </summary>
        public static Initializer HeUniform { get; } = new ScaledInitializer("HeUniform", uniform: true, useFanOut: false);

        /// <summary>
        /// He (Kaiming) normal: N(0, σ²) with σ = √(2 / fanIn). For ReLU and its variants
        /// </summary>
        public static Initializer HeNormal { get; } = new ScaledInitializer("HeNormal", uniform: false, useFanOut: false);

        /// <summary>
        /// The same value everywhere
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="value"/> is not finite</exception>
        public static Initializer Constant(float value)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The value must be finite.");
            }

            return new ConstantInitializer(value);
        }

        /// <summary>
        /// Uniform distribution in [<paramref name="minInclusive"/>, <paramref name="maxExclusive"/>)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A bound is not finite, or <paramref name="maxExclusive"/> is not
        /// greater than <paramref name="minInclusive"/></exception>
        public static Initializer Uniform(float minInclusive, float maxExclusive)
        {
            if (float.IsNaN(minInclusive) || float.IsInfinity(minInclusive))
            {
                throw new ArgumentOutOfRangeException(nameof(minInclusive), minInclusive, "The lower bound must be finite.");
            }

            if (float.IsNaN(maxExclusive) || float.IsInfinity(maxExclusive) || maxExclusive <= minInclusive)
            {
                throw new ArgumentOutOfRangeException(nameof(maxExclusive), maxExclusive,
                                                      $"The upper bound must be finite and greater than the lower bound {minInclusive}.");
            }

            return new UniformInitializer(minInclusive, maxExclusive);
        }

        /// <summary>
        /// Normal distribution with the mean and the standard deviation, for example N(0, 0.02²) of GPT-2
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The mean is not finite, or the standard deviation is negative or
        /// not finite</exception>
        public static Initializer Normal(float mean, float standardDeviation)
        {
            if (float.IsNaN(mean) || float.IsInfinity(mean))
            {
                throw new ArgumentOutOfRangeException(nameof(mean), mean, "The mean must be finite.");
            }

            // !(x >= 0) is true for NaN as well
            if (!(standardDeviation >= 0) || float.IsInfinity(standardDeviation))
            {
                throw new ArgumentOutOfRangeException(nameof(standardDeviation), standardDeviation,
                                                      "The standard deviation must be finite and not negative.");
            }

            return new NormalInitializer(mean, standardDeviation);
        }

        /// <summary>
        /// Sets the initial values of the tensor. Allocates nothing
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

            Fill(value.Data, fanIn, fanOut, random);
        }

        /// <summary>
        /// Sets the initial values: the arguments are checked by <see cref="Initialize"/>
        /// </summary>
        /// <param name="values">The data of the tensor</param>
        /// <param name="fanIn">Positive fan-in</param>
        /// <param name="fanOut">Positive fan-out</param>
        /// <param name="random">Source of the random values</param>
        protected abstract void Fill(Span<float> values, int fanIn, int fanOut, RandomGenerator random);

        private sealed class ConstantInitializer : Initializer
        {
            private readonly float _value;

            public ConstantInitializer(float value)
            {
                _value = value;
            }

            protected override void Fill(Span<float> values, int fanIn, int fanOut, RandomGenerator random)
            {
                values.Fill(_value);
            }

            public override string ToString()
            {
                return _value == 0 ? "Zeros" : $"Constant({_value.ToString("R", CultureInfo.InvariantCulture)})";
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

            protected override void Fill(Span<float> values, int fanIn, int fanOut, RandomGenerator random)
            {
                random.FillUniform(values, _minInclusive, _maxExclusive);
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

            protected override void Fill(Span<float> values, int fanIn, int fanOut, RandomGenerator random)
            {
                random.FillNormal(values, _mean, _standardDeviation);
            }

            public override string ToString()
            {
                return string.Format(CultureInfo.InvariantCulture, "Normal({0:R}, {1:R})", _mean, _standardDeviation);
            }
        }

        /// <summary>
        /// Xavier and He: the variance 2 / n, n = fanIn + fanOut (Xavier) or fanIn (He)
        /// </summary>
        private sealed class ScaledInitializer : Initializer
        {
            private readonly string _name;
            private readonly bool _uniform;
            private readonly bool _useFanOut;

            public ScaledInitializer(string name, bool uniform, bool useFanOut)
            {
                _name = name;
                _uniform = uniform;
                _useFanOut = useFanOut;
            }

            protected override void Fill(Span<float> values, int fanIn, int fanOut, RandomGenerator random)
            {
                // In double: the sum of the fans does not overflow, and Math.Sqrt is exact by IEEE 754,
                // so the scale is the same on every runtime
                double n = _useFanOut ? (double)fanIn + fanOut : fanIn;
                if (_uniform)
                {
                    // The variance of U(-l, l) is l² / 3 = 2 / n
                    float limit = (float)Math.Sqrt(6 / n);
                    random.FillUniform(values, -limit, limit);
                }
                else
                {
                    random.FillNormal(values, 0, (float)Math.Sqrt(2 / n));
                }
            }

            public override string ToString()
            {
                return _name;
            }
        }
    }
}
