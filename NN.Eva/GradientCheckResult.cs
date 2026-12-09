using System;
using System.Collections.Generic;
using System.Linq;

namespace NN.Eva
{
    /// <summary>
    /// Result of <see cref="GradientChecker"/>: whether the analytic gradients match the central differences and
    /// the layer keeps the contract of <see cref="Layers.ILayer"/> (the loss — of <see cref="Losses.ILoss"/>), with the result
    /// of each checked tensor
    /// </summary>
    public sealed class GradientCheckResult
    {
        internal GradientCheckResult(double tolerance, IReadOnlyList<GradientCheckTensorResult> tensors, IReadOnlyList<string> violations)
        {
            Tolerance = tolerance;
            Tensors = tensors;
            Violations = violations;
            Worst = tensors[0];
            foreach (GradientCheckTensorResult tensor in tensors)
            {
                if (tensor.Error > Worst.Error)
                {
                    Worst = tensor;
                }
            }
        }

        /// <summary>
        /// True if the error of every tensor is at most <see cref="Tolerance"/> and there are no <see cref="Violations"/>
        /// </summary>
        public bool Passed => Violations.Count == 0 && Worst.Error <= Tolerance;

        /// <summary>
        /// The largest allowed error of a tensor: <see cref="GradientChecker.Tolerance"/>
        /// </summary>
        public double Tolerance { get; }

        /// <summary>
        /// Results of the checked tensors: the inputs, then the distinct trainable parameters; for a loss — the predicted values
        /// </summary>
        public IReadOnlyList<GradientCheckTensorResult> Tensors { get; }

        /// <summary>
        /// The tensor with the largest error, the first of them on a tie
        /// </summary>
        public GradientCheckTensorResult Worst { get; }

        /// <summary>
        /// Violations of the contract of <see cref="Layers.ILayer"/> or <see cref="Losses.ILoss"/>, for example a gradient
        /// of a parameter overwritten instead of accumulated, or an input changed by the backward pass; empty if there are none
        /// </summary>
        public IReadOnlyList<string> Violations { get; }

        /// <summary>
        /// Number of the checked elements of all the tensors
        /// </summary>
        public int CheckedCount => Tensors.Sum(tensor => tensor.CheckedCount);

        /// <summary>
        /// For a message of a test, for example "Failed: the error 0.333 &gt; 0.01 at input 0 (38 elements checked), the worst
        /// element [1, 2]: analytic 1.5, numeric 1", with the violations after it
        /// </summary>
        public override string ToString()
        {
            string text = FormattableString.Invariant(
                $"{(Passed ? "Passed" : "Failed")}: the error {Worst.Error:G3} {(Worst.Error <= Tolerance ? "<=" : ">")} {Tolerance:G3} at {Worst.Name} ({CheckedCount} elements checked), the worst element [{string.Join(", ", Worst.WorstIndex)}]: analytic {Worst.WorstAnalytic:G7}, numeric {Worst.WorstNumeric:G7}");
            return Violations.Count == 0 ? text : text + ". " + string.Join(" ", Violations);
        }
    }
}
