using System;

namespace NN.Eva.Losses
{
    /// <summary>
    /// The functions: one pattern for all. Compute gets the whole data of the tensors, already checked by <see cref="Loss"/>.
    /// The terms are computed in double and summed in double. With and without the gradient the value has the same
    /// terms summed in the same order, so <see cref="Gradient"/> returns bit for bit the value of <see cref="Value"/>:
    /// the regression losses and the binary cross-entropy compute both in one loop, the cross-entropy has two branches
    /// that must stay alike
    /// </summary>
    public abstract partial class Loss
    {
        /// <summary>
        /// d = p − t, the term d², the derivative 2d
        /// </summary>
        private sealed class MeanSquaredErrorLoss : Loss
        {
            public MeanSquaredErrorLoss(LossReduction reduction)
                : base(reduction)
            {
            }

            private protected override string Name => "MeanSquaredError";

            private protected override double Compute(
                ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength)
            {
                double sum = 0;
                bool withGradient = !gradient.IsEmpty;
                for (int i = 0; i < predicted.Length; i++)
                {
                    double difference = (double)predicted[i] - expected[i];
                    sum += difference * difference;
                    if (withGradient)
                    {
                        gradient[i] = (float)(2 * difference * scale);
                    }
                }

                return sum;
            }
        }

        /// <summary>
        /// d = p − t, the term |d|, the derivative sign(d): 0 at d = 0, NaN for NaN
        /// </summary>
        private sealed class MeanAbsoluteErrorLoss : Loss
        {
            public MeanAbsoluteErrorLoss(LossReduction reduction)
                : base(reduction)
            {
            }

            private protected override string Name => "MeanAbsoluteError";

            private protected override double Compute(
                ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength)
            {
                double sum = 0;
                bool withGradient = !gradient.IsEmpty;
                for (int i = 0; i < predicted.Length; i++)
                {
                    double difference = (double)predicted[i] - expected[i];
                    sum += Math.Abs(difference);
                    if (withGradient)
                    {
                        // Math.Sign throws on NaN
                        double sign = difference > 0 ? 1 : difference < 0 ? -1 : difference == 0 ? 0 : double.NaN;
                        gradient[i] = (float)(sign * scale);
                    }
                }

                return sum;
            }
        }

        /// <summary>
        /// d = p − t, the term ½·d² for |d| ≤ δ, otherwise δ·(|d| − ½·δ); the derivative d clamped to [−δ, δ]
        /// </summary>
        private sealed class HuberLoss : Loss
        {
            private readonly double _delta;

            public HuberLoss(float delta, LossReduction reduction)
                : base(reduction)
            {
                _delta = delta;
            }

            private protected override string Name => "Huber";

            private protected override string? Setting => _delta == DefaultHuberDelta ? null : Format((float)_delta);

            private protected override double Compute(
                ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength)
            {
                double sum = 0;
                bool withGradient = !gradient.IsEmpty;
                for (int i = 0; i < predicted.Length; i++)
                {
                    double difference = (double)predicted[i] - expected[i];
                    double magnitude = Math.Abs(difference);
                    // NaN goes to the quadratic part: NaN <= δ is false
                    sum += magnitude > _delta ? _delta * (magnitude - 0.5 * _delta) : 0.5 * difference * difference;
                    if (withGradient)
                    {
                        double derivative = difference > _delta ? _delta : difference < -_delta ? -_delta : difference;
                        gradient[i] = (float)(derivative * scale);
                    }
                }

                return sum;
            }
        }

        /// <summary>
        /// The term for the logit x and the probability t: x·(1 − t) + ln(1 + e^(−x)) for x ≥ 0, −x·t + ln(1 + e^x)
        /// otherwise, the same as max(x, 0) − x·t + ln(1 + e^(−|x|)) without the cancellation of x − x·t.
        /// The derivative σ(x) − t: (1 − t) − σ(−x) for x ≥ 0, σ(x) − t otherwise, so σ(x) near 1 keeps the digits
        /// </summary>
        private sealed class BinaryCrossEntropyLoss : Loss
        {
            public BinaryCrossEntropyLoss(LossReduction reduction)
                : base(reduction)
            {
            }

            private protected override string Name => "BinaryCrossEntropyWithLogits";

            private protected override double Compute(
                ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength)
            {
                double sum = 0;
                bool withGradient = !gradient.IsEmpty;
                for (int i = 0; i < predicted.Length; i++)
                {
                    double x = predicted[i];
                    double t = expected[i];
                    double e = Math.Exp(-Math.Abs(x));
                    bool positive = x >= 0;
                    sum += (positive ? x * (1 - t) : -x * t) + SpecialFunctions.LogOnePlus(e);
                    if (withGradient)
                    {
                        // σ(−|x|) = e / (1 + e): the smaller of σ(x) and σ(−x), without the loss of digits
                        double small = e / (1 + e);
                        gradient[i] = (float)((positive ? (1 - t) - small : small - t) * scale);
                    }
                }

                return sum;
            }
        }

        /// <summary>
        /// For each row x of the logits with the class t and the maximum m at the index a: the exponents eⱼ = e^(xⱼ − m),
        /// in float as in <see cref="Layers.Activation.Softmax"/>, r = Σⱼ≠ₐ eⱼ in double, Σ = 1 + r. The term
        /// ln Σ − (xₜ − m) = ln(1 + r) − (xₜ − m): both parts are not negative, and ln(1 + r) keeps the digits of a small
        /// loss. The derivative eⱼ / Σ − [j = t]; for t = a it is −r / Σ, without the cancellation of 1 − 1 / Σ
        /// </summary>
        private sealed class CrossEntropyLoss : Loss
        {
            public CrossEntropyLoss(LossReduction reduction)
                : base(reduction)
            {
            }

            private protected override string Name => "CrossEntropy";

            private protected override void CheckShapes(Shape predicted, Shape expected)
            {
                bool fits = predicted.Rank >= 2 && predicted.Rank == expected.Rank + 1;
                for (int axis = 0; fits && axis < expected.Rank; axis++)
                {
                    fits = predicted[axis] == expected[axis];
                }

                if (!fits)
                {
                    string indices = predicted.Rank < 2
                        ? "the logits must have a dimension of the classes after the batch"
                        : $"for the logits {predicted} the indices are {new Shape(predicted.Dimensions.Slice(0, predicted.Rank - 1).ToArray())}";
                    throw new ArgumentException(
                        $"{this} expects the logits [batch, ..., classes] and the class indices of their shape without the last dimension: {indices}; the indices are {expected}.",
                        nameof(expected));
                }
            }

            private protected override void CheckValues(Tensor predicted, Tensor expected)
            {
                int classes = predicted.Shape[predicted.Shape.Rank - 1];
                ReadOnlySpan<float> indices = expected.Data;
                for (int i = 0; i < indices.Length; i++)
                {
                    float index = indices[i];
                    // NaN fails the first test, and the cast is safe after it
                    if (!(index >= 0 && index < classes) || index != (int)index)
                    {
                        throw new ArgumentException(
                            FormattableString.Invariant($"The class index of {this} at {expected.Shape.FormatIndices(i)} is {index:R}; it must be a whole number from 0 to {classes - 1}."),
                            nameof(expected));
                    }
                }
            }

            private protected override double Compute(
                ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength)
            {
                double sum = 0;
                bool withGradient = !gradient.IsEmpty;
                for (int row = 0; row < expected.Length; row++)
                {
                    int start = row * rowLength;
                    ReadOnlySpan<float> logits = predicted.Slice(start, rowLength);
                    int target = (int)expected[row];

                    // NaN is never greater: it does not become the maximum, but its exponent makes the sum NaN.
                    // A row only of −∞ or NaN has no maximum: all its exponents and r are NaN
                    float max = float.NegativeInfinity;
                    int maxIndex = -1;
                    for (int j = 0; j < rowLength; j++)
                    {
                        if (logits[j] > max)
                        {
                            max = logits[j];
                            maxIndex = j;
                        }
                    }

                    // Both branches sum the same float exponents in the same order: a change of one must go to the
                    // other, or Gradient stops returning the value of Value bit for bit
                    double rest = 0;
                    if (withGradient)
                    {
                        Span<float> rowGradient = gradient.Slice(start, rowLength);
                        for (int j = 0; j < rowLength; j++)
                        {
                            float e = FloatMath.Exp(logits[j] - max);
                            rowGradient[j] = e;
                            if (j != maxIndex)
                            {
                                rest += e;
                            }
                        }

                        double total = 1 + rest;
                        double inverse = scale / total;
                        float targetExponent = rowGradient[target];
                        for (int j = 0; j < rowLength; j++)
                        {
                            rowGradient[j] = (float)(rowGradient[j] * inverse);
                        }

                        rowGradient[target] = (float)(target == maxIndex ? -rest * inverse : (targetExponent / total - 1) * scale);
                    }
                    else
                    {
                        for (int j = 0; j < rowLength; j++)
                        {
                            if (j != maxIndex)
                            {
                                rest += FloatMath.Exp(logits[j] - max);
                            }
                        }
                    }

                    sum += SpecialFunctions.LogOnePlus(rest) - ((double)logits[target] - max);
                }

                return sum;
            }
        }
    }
}
