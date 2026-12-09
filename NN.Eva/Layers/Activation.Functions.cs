using System;

namespace NN.Eva.Layers
{
    /// <summary>
    /// The functions: one pattern for all, one class for each function, without branches by the settings per element.
    /// Compute and ComputeGradient get the whole data of the tensors; the arguments are already checked by
    /// <see cref="Activation"/>. The simple loops are replaced by vector operations in 8.2.
    /// The element-wise derivatives are computed by the input, not by the output: near saturation 1 − y loses
    /// the digits of the derivative, which is small there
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
        /// y = σ(x), y' = σ(x)·σ(−x): by x, not y·(1 − y) by the output as in PyTorch, which gives 0 instead of
        /// 4·10⁻⁸ at x = 17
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
                for (int i = 0; i < x.Length; i++)
                {
                    Sigmoids(x[i], out float positive, out float negative);
                    inputGradient[i] = outputGradient[i] * (positive * negative);
                }
            }
        }

        /// <summary>
        /// y = tanh(x), y' = 1 − tanh²(x) = 4e/(1 + e)², e = e^(−2|x|) ≤ 1: by x, without the loss of digits
        /// of 1 − y² by the output near saturation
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
                for (int i = 0; i < x.Length; i++)
                {
                    float e = FloatMath.Exp(-2 * Math.Abs(x[i]));
                    float onePlus = 1 + e;
                    inputGradient[i] = outputGradient[i] * (4 * e / (onePlus * onePlus));
                }
            }
        }

        /// <summary>
        /// y = max(x, 0); NaN stays NaN, −0 gives 0. y' = 1 for x &gt; 0, 0 for x ≤ 0, NaN for NaN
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
                    float value = x[i];
                    inputGradient[i] = value > 0 ? outputGradient[i] : value <= 0 ? 0 : float.NaN;
                }
            }
        }

        /// <summary>
        /// y = x for x &gt; 0, otherwise a·x; y' = 1 or a, NaN for NaN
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
                return SettingChecks.Format("LeakyRelu", _negativeSlope);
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
                    float value = x[i];
                    inputGradient[i] = value > 0 ? outputGradient[i] : value <= 0 ? _negativeSlope * outputGradient[i] : float.NaN;
                }
            }
        }

        /// <summary>
        /// y = x for x &gt; 0, otherwise α·(eˣ − 1); y' = 1 or α·eˣ. In double: eˣ − 1 by
        /// <see cref="SpecialFunctions.ExpMinusOne"/> keeps the digits near zero, and y' is computed by x,
        /// not as y + α, which loses them for large negative x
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
                return _alpha == 1 ? "Elu" : SettingChecks.Format("Elu", _alpha);
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i];
                    y[i] = value > 0 ? value : (float)(_alpha * SpecialFunctions.ExpMinusOne(value));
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
        /// Exact GELU: y = x·Φ(x), y' = Φ(x) + x·φ(x), in double; Φ(x) = ½·erfc(−x/√2), φ(x) = e^(−x²/2)/√(2π)
        /// </summary>
        private sealed class GeluActivation : Activation
        {
            public override string ToString()
            {
                return "Gelu";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    y[i] = (float)(value * Cdf(value));
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    double density = InverseSqrtTwoPi * Math.Exp(-0.5 * value * value);
                    inputGradient[i] = (float)(outputGradient[i] * (Cdf(value) + value * density));
                }
            }

            private static double Cdf(double x)
            {
                return 0.5 * SpecialFunctions.Erfc(-x * InverseSqrtTwo);
            }
        }

        /// <summary>
        /// GELU by tanh, as in GPT-2: y = x·Φ(x), y' = Φ(x) + x·dΦ/dx, in double, with
        /// Φ(x) ≈ ½·(1 + tanh u) = σ(2u), u = √(2/π)·(x + 0.044715·x³), dΦ/dx = σ(2u)·σ(−2u)·2u'.
        /// The form with σ keeps the digits of Φ for negative x, where 1 + tanh u would lose them
        /// </summary>
        private sealed class GeluTanhActivation : Activation
        {
            public override string ToString()
            {
                return "Gelu(Tanh)";
            }

            private protected override void Compute(ReadOnlySpan<float> x, Span<float> y, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    y[i] = (float)(value * Cdf(value, out _));
                }
            }

            private protected override void ComputeGradient(
                ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> outputGradient, Span<float> inputGradient, int rowLength)
            {
                for (int i = 0; i < x.Length; i++)
                {
                    double value = x[i];
                    double cdf = Cdf(value, out double density);
                    inputGradient[i] = (float)(outputGradient[i] * (cdf + value * density));
                }
            }

            /// <summary>
            /// σ(2u) and its derivative by x
            /// </summary>
            private static double Cdf(double x, out double derivative)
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
            private protected override bool OverLastDimension => true;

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
