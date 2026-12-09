using System;
using System.Globalization;

namespace NN.Eva.Losses
{
    /// <summary>
    /// The loss functions of the library: <see cref="MeanSquaredError()"/>, <see cref="MeanAbsoluteError()"/>,
    /// <see cref="Huber()"/>, <see cref="BinaryCrossEntropyWithLogits()"/> and <see cref="CrossEntropy()"/>
    /// </summary>
    /// <remarks>
    /// <para>
    /// The value is a mean over the batch and the positions by default; a <see cref="LossReduction"/> sets a sum
    /// or a sum per example instead. The sums are in double. The losses keep nothing, so one instance serves any
    /// number of models and threads. <see cref="ILoss.Value"/> and <see cref="ILoss.Gradient"/> allocate nothing.
    /// </para>
    /// <para>
    /// The classifiers take the logits, not the probabilities: <see cref="BinaryCrossEntropyWithLogits()"/> applies
    /// the sigmoid, <see cref="CrossEntropy()"/> the softmax inside, in a stable form, and the gradient is exact also
    /// where the probability is near 0 or 1. Finite logits give a finite value and gradient. NaN in the predicted
    /// values gives NaN.
    /// </para>
    /// <para>
    /// The value is in double and stays finite for finite floats. The gradient is in float, and only the gradient of
    /// <see cref="MeanSquaredError()"/> grows with the difference d = p − t: 2·d, divided by the count for the mean,
    /// becomes infinity when it is beyond <see cref="float.MaxValue"/>, e.g. for p = <see cref="float.MaxValue"/> and
    /// t = −<see cref="float.MaxValue"/>. The gradients of the other losses stay finite: of <see cref="MeanAbsoluteError()"/>
    /// at most 1, of <see cref="Huber()"/> at most δ, of <see cref="CrossEntropy()"/> at most 1, of
    /// <see cref="BinaryCrossEntropyWithLogits()"/> at most 1 + |t|.
    /// </para>
    /// <para>
    /// All the losses are methods: each has the setting of the reduction, and the methods may get overloads with other
    /// settings without breaking the code of the users, as <see cref="Layers.Activation"/>. An own loss implements
    /// <see cref="ILoss"/>.
    /// </para>
    /// </remarks>
    public abstract partial class Loss : ILoss
    {
        private const float DefaultHuberDelta = 1;

        private static readonly Loss[] MeanSquaredErrorInstances = { new MeanSquaredErrorLoss(LossReduction.Mean), new MeanSquaredErrorLoss(LossReduction.Sum), new MeanSquaredErrorLoss(LossReduction.SumPerExample) };
        private static readonly Loss[] MeanAbsoluteErrorInstances = { new MeanAbsoluteErrorLoss(LossReduction.Mean), new MeanAbsoluteErrorLoss(LossReduction.Sum), new MeanAbsoluteErrorLoss(LossReduction.SumPerExample) };
        private static readonly Loss[] HuberInstances = { new HuberLoss(DefaultHuberDelta, LossReduction.Mean), new HuberLoss(DefaultHuberDelta, LossReduction.Sum), new HuberLoss(DefaultHuberDelta, LossReduction.SumPerExample) };
        private static readonly Loss[] BinaryCrossEntropyInstances = { new BinaryCrossEntropyLoss(LossReduction.Mean), new BinaryCrossEntropyLoss(LossReduction.Sum), new BinaryCrossEntropyLoss(LossReduction.SumPerExample) };
        private static readonly Loss[] CrossEntropyInstances = { new CrossEntropyLoss(LossReduction.Mean), new CrossEntropyLoss(LossReduction.Sum), new CrossEntropyLoss(LossReduction.SumPerExample) };

        private readonly LossReduction _reduction;

        /// <summary>
        /// Only the losses of the library
        /// </summary>
        private protected Loss(LossReduction reduction)
        {
            _reduction = reduction;
        }

        /// <summary>
        /// The mean squared error (p − t)²: the regression and the noise of a diffusion model
        /// </summary>
        public static Loss MeanSquaredError()
        {
            return MeanSquaredErrorInstances[0];
        }

        /// <summary>
        /// The squared error (p − t)², reduced by <paramref name="reduction"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss MeanSquaredError(LossReduction reduction)
        {
            return MeanSquaredErrorInstances[CheckReduction(reduction)];
        }

        /// <summary>
        /// The mean absolute error |p − t|: less sensitive to outliers. The derivative at p = t is 0, as in PyTorch
        /// </summary>
        public static Loss MeanAbsoluteError()
        {
            return MeanAbsoluteErrorInstances[0];
        }

        /// <summary>
        /// The absolute error |p − t|, reduced by <paramref name="reduction"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss MeanAbsoluteError(LossReduction reduction)
        {
            return MeanAbsoluteErrorInstances[CheckReduction(reduction)];
        }

        /// <summary>
        /// The Huber loss with δ = 1: ½·d² for |d| ≤ δ, otherwise δ·(|d| − ½·δ), d = p − t. Quadratic near zero,
        /// linear for outliers, as nn.HuberLoss of PyTorch
        /// </summary>
        public static Loss Huber()
        {
            return HuberInstances[0];
        }

        /// <summary>
        /// The Huber loss with δ = 1, reduced by <paramref name="reduction"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss Huber(LossReduction reduction)
        {
            return HuberInstances[CheckReduction(reduction)];
        }

        /// <summary>
        /// The Huber loss with the threshold <paramref name="delta"/> between the quadratic and the linear parts
        /// </summary>
        /// <remarks>δ = 1 gives the instance of <see cref="Huber()"/></remarks>
        /// <param name="delta">The threshold δ</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="delta"/> is not positive and finite</exception>
        public static Loss Huber(float delta)
        {
            return Huber(delta, LossReduction.Mean);
        }

        /// <summary>
        /// The Huber loss with the threshold <paramref name="delta"/>, reduced by <paramref name="reduction"/>
        /// </summary>
        /// <param name="delta">The threshold δ</param>
        /// <param name="reduction">The reduction</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="delta"/> is not positive and finite, or
        /// <paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss Huber(float delta, LossReduction reduction)
        {
            if (!(delta > 0) || float.IsInfinity(delta))
            {
                throw new ArgumentOutOfRangeException(nameof(delta), delta, "The delta must be positive and finite.");
            }

            int index = CheckReduction(reduction);
            return delta == DefaultHuberDelta ? HuberInstances[index] : new HuberLoss(delta, reduction);
        }

        /// <summary>
        /// The binary cross-entropy by the logits x: −t·ln σ(x) − (1 − t)·ln(1 − σ(x)), as nn.BCEWithLogitsLoss of PyTorch.
        /// The expected values t are the probabilities of the class 1: usually 0 or 1, or between them for the smoothed
        /// labels of a GAN. In a stable form: max(x, 0) − x·t + ln(1 + e^(−|x|)), the gradient is σ(x) − t
        /// </summary>
        public static Loss BinaryCrossEntropyWithLogits()
        {
            return BinaryCrossEntropyInstances[0];
        }

        /// <summary>
        /// The binary cross-entropy by the logits, reduced by <paramref name="reduction"/>: the reconstruction of a VAE
        /// is the sum over the pixels, <see cref="LossReduction.SumPerExample"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss BinaryCrossEntropyWithLogits(LossReduction reduction)
        {
            return BinaryCrossEntropyInstances[CheckReduction(reduction)];
        }

        /// <summary>
        /// The cross-entropy by the logits and the class indices, as nn.CrossEntropyLoss of PyTorch: for each position
        /// −ln softmax(x)ₜ = ln Σⱼ e^xⱼ − xₜ, the gradient is softmax(x) − one-hot(t)
        /// </summary>
        /// <remarks>
        /// The logits are <c>[batch, classes]</c> or <c>[batch, time, classes]</c>, any rank from 2 with the classes last;
        /// the expected values are the class indices of the shape of the logits without the last dimension:
        /// <c>[batch]</c> or <c>[batch, time]</c>. An index is a whole float from 0 to classes − 1: float is exact up to
        /// 2²⁴, more than any vocabulary. The mean is over the positions. A logit −∞ is a masked class; a row only of −∞
        /// gives NaN, as in PyTorch
        /// </remarks>
        public static Loss CrossEntropy()
        {
            return CrossEntropyInstances[0];
        }

        /// <summary>
        /// The cross-entropy by the logits and the class indices, reduced by <paramref name="reduction"/>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="reduction"/> is not a value of <see cref="LossReduction"/></exception>
        public static Loss CrossEntropy(LossReduction reduction)
        {
            return CrossEntropyInstances[CheckReduction(reduction)];
        }

        /// <inheritdoc/>
        /// <exception cref="ArgumentNullException">A tensor is null</exception>
        /// <exception cref="ArgumentException">The shapes do not fit, or a class index is wrong</exception>
        public double Value(Tensor predicted, Tensor expected)
        {
            CheckArguments(predicted, expected);
            return Compute(predicted.Data, expected.Data, Span<float>.Empty, 0, LastDimension(predicted)) / Divisor(predicted, expected);
        }

        /// <inheritdoc/>
        /// <exception cref="ArgumentNullException">A tensor is null</exception>
        /// <exception cref="ArgumentException">The shapes do not fit, the gradient overlaps another tensor, or a class
        /// index is wrong; the gradient is not changed then</exception>
        public double Gradient(Tensor predicted, Tensor expected, Tensor gradient)
        {
            if (gradient == null)
            {
                throw new ArgumentNullException(nameof(gradient));
            }

            CheckArguments(predicted, expected);
            if (gradient.Shape != predicted.Shape)
            {
                throw new ArgumentException(
                    $"The gradient of {this} must have the shape of the predicted values {predicted.Shape}; it is {gradient.Shape}.", nameof(gradient));
            }

            CheckDisjoint(gradient, predicted, "the predicted values");
            CheckDisjoint(gradient, expected, "the expected values");

            double divisor = Divisor(predicted, expected);
            return Compute(predicted.Data, expected.Data, gradient.Data, 1 / divisor, LastDimension(predicted)) / divisor;
        }

        /// <summary>
        /// The name with the settings, for example "MeanSquaredError", "Huber(0.5)" or "CrossEntropy(Sum)"
        /// </summary>
        public sealed override string ToString()
        {
            string? setting = Setting;
            string? reduction = _reduction == LossReduction.Mean ? null : _reduction.ToString();
            if (setting == null && reduction == null)
            {
                return Name;
            }

            return Name + "(" + (setting != null && reduction != null ? setting + ", " + reduction : setting ?? reduction) + ")";
        }

        /// <summary>
        /// The name of the function, without the settings
        /// </summary>
        private protected abstract string Name { get; }

        /// <summary>
        /// The text of the settings besides the reduction, or null when they are the defaults
        /// </summary>
        private protected virtual string? Setting => null;

        /// <summary>
        /// The sum of the losses of the terms; with a <paramref name="gradient"/> of the length of
        /// <paramref name="predicted"/> also writes there the derivatives multiplied by <paramref name="scale"/>.
        /// The sum must not depend on whether the gradient is written: <see cref="Gradient"/> returns the value of
        /// <see cref="Value"/>
        /// </summary>
        /// <param name="predicted">The predicted values</param>
        /// <param name="expected">The expected values, checked by <see cref="CheckShapes"/> and <see cref="CheckValues"/></param>
        /// <param name="gradient">Empty for the value only, otherwise overwritten</param>
        /// <param name="scale">1 / the divisor of the reduction</param>
        /// <param name="rowLength">The last dimension of the predicted values: the number of classes</param>
        private protected abstract double Compute(
            ReadOnlySpan<float> predicted, ReadOnlySpan<float> expected, Span<float> gradient, double scale, int rowLength);

        /// <summary>
        /// Checks the shapes; by default the expected values have the shape of the predicted ones
        /// </summary>
        private protected virtual void CheckShapes(Shape predicted, Shape expected)
        {
            if (expected != predicted)
            {
                throw new ArgumentException(
                    $"The expected values of {this} must have the shape of the predicted ones {predicted}; it is {expected}.", nameof(expected));
            }
        }

        /// <summary>
        /// Checks the expected values before anything is written; by default any values are allowed
        /// </summary>
        private protected virtual void CheckValues(Tensor predicted, Tensor expected)
        {
        }

        private static int CheckReduction(LossReduction reduction)
        {
            if (reduction != LossReduction.Mean && reduction != LossReduction.Sum && reduction != LossReduction.SumPerExample)
            {
                throw new ArgumentOutOfRangeException(nameof(reduction), reduction, "Unknown reduction of a loss.");
            }

            return (int)reduction;
        }

        private static int LastDimension(Tensor tensor)
        {
            return tensor.Shape[tensor.Shape.Rank - 1];
        }

        private static string Format(float value)
        {
            return value.ToString("R", CultureInfo.InvariantCulture);
        }

        private void CheckArguments(Tensor predicted, Tensor expected)
        {
            if (predicted == null)
            {
                throw new ArgumentNullException(nameof(predicted));
            }

            if (expected == null)
            {
                throw new ArgumentNullException(nameof(expected));
            }

            if (predicted.Shape.Rank == 0)
            {
                throw new ArgumentException($"{this} expects the predicted values [batch, ...] with the batch first; they are {predicted.Shape}.", nameof(predicted));
            }

            CheckShapes(predicted.Shape, expected.Shape);
            CheckValues(predicted, expected);
        }

        private void CheckDisjoint(Tensor gradient, Tensor read, string readName)
        {
            if (gradient.Data.Overlaps(read.Data))
            {
                throw new ArgumentException($"In {this}, the gradient overlaps {readName}: it must not overlap the other tensors.", nameof(gradient));
            }
        }

        /// <summary>
        /// The divisor of the sum: the number of the terms (the expected values), the batch or 1
        /// </summary>
        private double Divisor(Tensor predicted, Tensor expected)
        {
            switch (_reduction)
            {
                case LossReduction.Mean:
                    return expected.Shape.ElementCount;
                case LossReduction.SumPerExample:
                    return predicted.Shape[0];
                default:
                    return 1;
            }
        }
    }
}
