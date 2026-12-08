using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// Computationally efficient alternative to ActivationTANH.
    /// Its output is in the range [-1, 1], and it is derivable.
    /// Elliott, D.L. "A better activation function for artificial neural networks", 1993
    /// http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.46.7204&amp;rep=rep1&amp;type=pdf
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationElliottSymmetric : IActivationFunction
    {
        public double Alpha { get; set; } = 1;

        public double ActivationFunction(double x) => (x * Alpha) / (1 + Math.Abs(x * Alpha));

        public double DerivativeFunction(double x)
        {
            var denominator = 1.0 + Math.Abs(x * Alpha);
            return (Alpha * 1.0) / (denominator * denominator);
        }

        /// <summary>
        /// Derivative by the output y = f(x): 1 / (1 + |αx|) = 1 - |y|.
        /// Before, the formula by x was applied to y
        /// </summary>
        public double Derivative2Function(double y)
        {
            double oneMinusAbs = 1.0 - Math.Abs(y);
            return Alpha * oneMinusAbs * oneMinusAbs;
        }
    }
}
