using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// Alternative to ActivationSigmoid
    /// Its output is in the range [0, 1] and it is output.
    /// Elliott, D.L. "Improved activation function for artificial neural networks", 1993
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationElliott : IActivationFunction
    {
        public double Alpha { get; set; } = 1;

        public double ActivationFunction(double x) => (x * Alpha) / 2 / (1 + Math.Abs(x * Alpha)) + 0.5;

        public double DerivativeFunction(double x) => Alpha / (2.0 * (1.0 + Math.Abs(x * Alpha)) * (1 + Math.Abs(x * Alpha)));

        /// <summary>
        /// Derivative by the output y = f(x): 1 / (1 + |αx|) = 1 - |2y - 1|.
        /// Before, the formula by x was applied to y
        /// </summary>
        public double Derivative2Function(double y)
        {
            double oneMinusAbs = 1.0 - Math.Abs(2.0 * y - 1.0);
            return Alpha / 2.0 * oneMinusAbs * oneMinusAbs;
        }
    }
}
