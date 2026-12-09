using System;

namespace NN.Eva.Layers
{
    /// <summary>
    /// The functions: one pattern for all. Compute and ComputeGradient get the whole data of the tensors; the arguments
    /// are already checked by <see cref="Activation"/>. The simple loops are replaced by vector operations in 8.2
    /// </summary>
    public abstract partial class Activation
    {
        /// <summary>
        /// √(2/π) for the tanh approximation of GELU
        /// </summary>
        private const double SqrtTwoOverPi = 0.79788456080286535588;

        /// <summary>
        /// 1/√2 for Φ(x) = ½·erfc(−x/√2)
        /// </summary>
        private const double InverseSqrtTwo = 0.70710678118654752440;

        /// <summary>
        /// 1/√(2π): the density of the standard normal distribution at 0
        /// </summary>
        private const double InverseSqrtTwoPi = 0.39894228040143267794;

        /// <summary>
        /// The coefficient of x³ in the tanh approximation of GELU
        /// </summary>
        private const double GeluCubic = 0.044715;

        /// <summary>
        /// σ(x) and σ(−x) = 1 − σ(x) by one exponent of −|x| ≤ 0, which does not overflow. Both are accurate also where
        /// they are small: 1 − σ(x) would lose the digits of σ(−x) for large x
        /// </summary>
        private static void Sigmoids(float x, out float positive, out float negative)
        {
            float e = FloatMath.Exp(-Math.Abs(x));
            float p = 1 / (1 + e);
            if (x >= 0)
            {
                positive = p;
                negative = e * p;
            }
            else
            {
                positive = e * p;
                negative = p;
            }
        }

        /// <summary>
        /// σ(x) and σ(−x) in double, as <see cref="Sigmoids(float, out float, out float)"/>
        /// </summary>
        private static void Sigmoids(double x, out double positive, out double negative)
        {
            double e = Math.Exp(-Math.Abs(x));
            double p = 1 / (1 + e);
            if (x >= 0)
            {
                positive = p;
                negative = e * p;
            }
            else
            {
                positive = e * p;
                negative = p;
            }
        }

        private sealed class LinearActivation : Activation
        {
            public override string ToString()
            {
                return "Linear";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                x.CopyTo(y);
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                outputGradient.CopyTo(inputGradient);
            }
        }

        /// <summary>
        /// y = σ(x), y' = y·(1 − y)
        /// </summary>
        private sealed class SigmoidActivation : Activation
        {
            public override string ToString()
            {
                return "Sigmoid";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    Sigmoids(x[i], out y[i], out _);
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < y.Length; i++)
                {
                    inputGradient[i] = outputGradient[i] * y[i] * (1 - y[i]);
                }
            }
        }

        /// <summary>
        /// y = tanh(x), y' = 1 − y²
        /// </summary>
        private sealed class TanhActivation : Activation
        {
            public override string ToString()
            {
                return "Tanh";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    y[i] = FloatMath.Tanh(x[i]);
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < y.Length; i++)
                {
                    inputGradient[i] = outputGradient[i] * (1 - y[i] * y[i]);
                }
            }
        }

        /// <summary>
        /// y = max(x, 0); NaN stays NaN, −0 gives 0. y' = 1 for x &gt; 0, otherwise 0
        /// </summary>
        private sealed class ReluActivation : Activation
        {
            public override string ToString()
            {
                return "Relu";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i];
                    y[i] = value > 0 || float.IsNaN(value) ? value : 0;
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    inputGradient[i] = x[i] > 0 ? outputGradient[i] : 0;
                }
            }
        }

        /// <summary>
        /// y = x for x &gt; 0, otherwise a·x; y' = 1 or a
        /// </summary>
        private sealed class LeakyReluActivation : Activation
        {
            private readonly float _negativeSlope;

            public LeakyReluActivation(float negativeSlope)
            {
                _negativeSlope = negativeSlope;
            }

            public override string ToString()
            {
                return Format("LeakyRelu", _negativeSlope);
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i];
                    y[i] = value > 0 ? value : _negativeSlope * value;
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    inputGradient[i] = x[i] > 0 ? outputGradient[i] : _negativeSlope * outputGradient[i];
                }
            }
        }

        /// <summary>
        /// y = x for x &gt; 0, otherwise α·(eˣ − 1); y' = 1 or α·eˣ. The exponent is in double: eˣ − 1 keeps the digits
        /// near zero, and y' is computed by x, not as y + α, which loses them for large negative x
        /// </summary>
        private sealed class EluActivation : Activation
        {
            private readonly float _alpha;

            public EluActivation(float alpha)
            {
                _alpha = alpha;
            }

            public override string ToString()
            {
                return _alpha == 1 ? "Elu" : Format("Elu", _alpha);
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i];
                    y[i] = value > 0 ? value : (float)(_alpha * (Math.Exp(value) - 1));
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i];
                    inputGradient[i] = value > 0 ? outputGradient[i] : (float)(outputGradient[i] * (_alpha * Math.Exp(value)));
                }
            }
        }

        /// <summary>
        /// y = x·Φ(x), y' = Φ(x) + x·φ(x), in double. Exact: Φ(x) = ½·erfc(−x/√2), φ(x) = e^(−x²/2)/√(2π).
        /// By tanh: Φ(x) ≈ ½·(1 + tanh u) = σ(2u), u = √(2/π)·(x + 0.044715·x³), and φ(x) ≈ dΦ/dx = σ(2u)·σ(−2u)·2u'.
        /// The form with σ keeps the digits of Φ for negative x, where 1 + tanh u would lose them
        /// </summary>
        private sealed class GeluActivation : Activation
        {
            private readonly GeluApproximation _approximation;

            public GeluActivation(GeluApproximation approximation)
            {
                _approximation = approximation;
            }

            public override string ToString()
            {
                return _approximation == GeluApproximation.Tanh ? "Gelu(Tanh)" : "Gelu";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    double cdf = _approximation == GeluApproximation.Tanh ? TanhCdf(value, out _) : ExactCdf(value);
                    y[i] = (float)(value * cdf);
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    double cdf;
                    double density;
                    if (_approximation == GeluApproximation.Tanh)
                    {
                        cdf = TanhCdf(value, out density);
                    }
                    else
                    {
                        cdf = ExactCdf(value);
                        density = InverseSqrtTwoPi * Math.Exp(-0.5 * value * value);
                    }

                    inputGradient[i] = (float)(outputGradient[i] * (cdf + value * density));
                }
            }

            private static double ExactCdf(double x)
            {
                return 0.5 * SpecialFunctions.Erfc(-x * InverseSqrtTwo);
            }

            /// <summary>
            /// σ(2u) and its derivative by x
            /// </summary>
            private static double TanhCdf(double x, out double derivative)
            {
                double square = x * x;
                double u = SqrtTwoOverPi * (x + GeluCubic * square * x);
                Sigmoids(2 * u, out double positive, out double negative);
                derivative = positive * negative * 2 * SqrtTwoOverPi * (1 + 3 * GeluCubic * square);
                return positive;
            }
        }

        /// <summary>
        /// y = x·σ(x), y' = σ(x)·(1 + x·σ(−x))
        /// </summary>
        private sealed class SiluActivation : Activation
        {
            public override string ToString()
            {
                return "Silu";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    Sigmoids(x[i], out float positive, out _);
                    y[i] = x[i] * positive;
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    Sigmoids(x[i], out float positive, out float negative);
                    inputGradient[i] = outputGradient[i] * positive * (1 + x[i] * negative);
                }
            }
        }

        /// <summary>
        /// Over each row of the last dimension: yᵢ = e^(xᵢ − max) / Σⱼ e^(xⱼ − max), the sum in double.
        /// ∂L/∂xᵢ = yᵢ·(gᵢ − Σⱼ gⱼ·yⱼ), the sum in double
        /// </summary>
        private sealed class SoftmaxActivation : Activation
        {
            public override string ToString()
            {
                return "Softmax";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int start = 0; start < x.Length; start += rowLength)
                {
                    ReadOnlySpan<float> xRow = x.Slice(start, rowLength);
                    Span<float> yRow = y.Slice(start, rowLength);

                    // NaN is never greater, so it does not become the maximum, but its exponent makes the sum NaN
                    float max = float.NegativeInfinity;
                    for (int i = 0; i < rowLength; i++)
                    {
                        if (xRow[i] > max)
                        {
                            max = xRow[i];
                        }
                    }

                    double sum = 0;
                    for (int i = 0; i < rowLength; i++)
                    {
                        float e = FloatMath.Exp(xRow[i] - max);
                        yRow[i] = e;
                        sum += e;
                    }

                    for (int i = 0; i < rowLength; i++)
                    {
                        yRow[i] = (float)(yRow[i] / sum);
                    }
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int start = 0; start < y.Length; start += rowLength)
                {
                    ReadOnlySpan<float> yRow = y.Slice(start, rowLength);
                    ReadOnlySpan<float> gRow = outputGradient.Slice(start, rowLength);
                    Span<float> dxRow = inputGradient.Slice(start, rowLength);

                    double dot = 0;
                    for (int i = 0; i < rowLength; i++)
                    {
                        dot += (double)gRow[i] * yRow[i];
                    }

                    for (int i = 0; i < rowLength; i++)
                    {
                        dxRow[i] = (float)(yRow[i] * (gRow[i] - dot));
                    }
                }
            }
        }
    }
}
