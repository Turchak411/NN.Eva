using System;
using System.Globalization;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The test "overfitting one batch" (docs/IMPROVEMENTS.md, 14.6): a model must learn one small batch almost to zero
    /// loss. A wrong gradient of a layer or a wrong connection of the graph usually stops the loss early: a quick check
    /// for each new layer and model of the next items. A step is any code that trains one step and returns the loss
    /// </summary>
    internal static class OneBatchOverfit
    {
        /// <summary>
        /// Repeats <paramref name="step"/> until its loss is at most <paramref name="target"/>, at most
        /// <paramref name="maxSteps"/> times
        /// </summary>
        /// <returns>The number of steps till the target, or −1 if it is not reached; the first and the last losses</returns>
        public static (int Steps, double FirstLoss, double LastLoss) Run(Func<double> step, double target, int maxSteps)
        {
            double first = double.NaN;
            double last = double.NaN;
            for (int count = 1; count <= maxSteps; count++)
            {
                last = step();
                if (count == 1)
                {
                    first = last;
                }

                if (last <= target)
                {
                    return (count, first, last);
                }

                // NaN fails the test above and stops here
                if (double.IsNaN(last) || double.IsInfinity(last))
                {
                    break;
                }
            }

            return (-1, first, last);
        }

        /// <summary>
        /// Asserts that <paramref name="step"/> reaches the loss <paramref name="target"/> in <paramref name="maxSteps"/>
        /// steps; returns the number of steps
        /// </summary>
        public static int AssertReaches(Func<double> step, double target, int maxSteps)
        {
            (int steps, double first, double last) = Run(step, target, maxSteps);
            Assert.That(
                steps,
                Is.Positive,
                string.Format(CultureInfo.InvariantCulture, "The loss went from {0:G6} to {1:G6}, not to {2:G6}, in {3} steps.", first, last, target, maxSteps));
            return steps;
        }
    }
}
