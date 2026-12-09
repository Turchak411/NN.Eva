using System;
using System.Collections.Generic;

namespace NN.Eva
{
    /// <summary>
    /// Result of <see cref="GradientChecker"/> for one tensor, an input or a parameter: the error of its checked
    /// elements and the element with the largest difference
    /// </summary>
    public sealed class GradientCheckTensorResult
    {
        internal GradientCheckTensorResult(
            string name,
            double error,
            int checkedCount,
            IReadOnlyList<int> worstIndex,
            double worstAnalytic,
            double worstNumeric)
        {
            Name = name;
            Error = error;
            CheckedCount = checkedCount;
            WorstIndex = worstIndex;
            WorstAnalytic = worstAnalytic;
            WorstNumeric = worstNumeric;
        }

        /// <summary>
        /// "input 0", "input 1"… or "parameter 0 (weights)": the index in <see cref="Layers.ILayer.Parameters"/> and the name;
        /// "predicted" for <see cref="GradientChecker.CheckLoss"/>
        /// </summary>
        public string Name { get; }

        /// <summary>
        /// ‖a − n‖ / max(‖a‖, ‖n‖, <see cref="GradientChecker.MinimumMagnitude"/>) over the checked elements, for the
        /// analytic gradients a and the numeric ones n; positive infinity if a gradient is not a number or infinite
        /// </summary>
        public double Error { get; }

        /// <summary>
        /// Number of the checked elements
        /// </summary>
        public int CheckedCount { get; }

        /// <summary>
        /// Index of the element with the largest |a − n|, one number per dimension; for an input the first one is the example
        /// </summary>
        public IReadOnlyList<int> WorstIndex { get; }

        /// <summary>
        /// The gradient of the worst element computed by the layer
        /// </summary>
        public double WorstAnalytic { get; }

        /// <summary>
        /// The gradient of the worst element by the central difference
        /// </summary>
        public double WorstNumeric { get; }

        /// <summary>
        /// For example "input 0: the error 3.2E-05 (20 elements), the worst element [1, 2]: analytic 0.5, numeric 0.50001"
        /// </summary>
        public override string ToString()
        {
            return FormattableString.Invariant(
                $"{Name}: the error {Error:G3} ({CheckedCount} elements), the worst element [{string.Join(", ", WorstIndex)}]: analytic {WorstAnalytic:G7}, numeric {WorstNumeric:G7}");
        }
    }
}
