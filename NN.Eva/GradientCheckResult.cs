using System;
using System.Collections.Generic;

namespace NN.Eva
{
    /// <summary>
    /// Result of <see cref="GradientChecker"/>: whether the analytic gradients match the central differences,
    /// and the worst element
    /// </summary>
    public sealed class GradientCheckResult
    {
        internal GradientCheckResult(
            double tolerance,
            int checkedCount,
            double worstError,
            string worstTensor,
            IReadOnlyList<int> worstIndex,
            double worstAnalytic,
            double worstNumeric)
        {
            Tolerance = tolerance;
            CheckedCount = checkedCount;
            WorstError = worstError;
            WorstTensor = worstTensor;
            WorstIndex = worstIndex;
            WorstAnalytic = worstAnalytic;
            WorstNumeric = worstNumeric;
        }

        /// <summary>
        /// True if the error of every checked element is at most <see cref="Tolerance"/>
        /// </summary>
        public bool Passed => WorstError <= Tolerance;

        /// <summary>
        /// The largest allowed error: <see cref="GradientChecker.Tolerance"/>
        /// </summary>
        public double Tolerance { get; }

        /// <summary>
        /// Number of the checked elements of all the tensors
        /// </summary>
        public int CheckedCount { get; }

        /// <summary>
        /// The largest relative error; positive infinity if a gradient is not a number or infinite
        /// </summary>
        public double WorstError { get; }

        /// <summary>
        /// The tensor of the worst element: "input 0", "input 1"… or the name of a parameter, for example "weights"
        /// </summary>
        public string WorstTensor { get; }

        /// <summary>
        /// Index of the worst element in its tensor, one number per dimension; for an input the first one is the example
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
        /// For a message of a test, for example "Failed: the relative error 0.1 &gt; 0.01 at input 0 [1, 2]: analytic 1.1,
        /// numeric 1 (38 elements checked)"
        /// </summary>
        public override string ToString()
        {
            return FormattableString.Invariant(
                $"{(Passed ? "Passed" : "Failed")}: the relative error {WorstError:G3} {(Passed ? "<=" : ">")} {Tolerance:G3} at {WorstTensor} [{string.Join(", ", WorstIndex)}]: analytic {WorstAnalytic:G7}, numeric {WorstNumeric:G7} ({CheckedCount} elements checked)");
        }
    }
}
