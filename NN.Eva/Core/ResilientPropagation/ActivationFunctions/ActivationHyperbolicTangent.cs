using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// The hyperbolic tangent activation function
    /// https://neurohive.io/ru/osnovy-data-science/activation-functions/
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationHyperbolicTangent : IActivationFunction
    {
        public double ActivationFunction(double x) => Math.Tanh(x);

        /// <summary>
        /// Derivative by the input x (before, the formula by the output 1 - x² was used)
        /// </summary>
        public double DerivativeFunction(double x)
        {
            double y = Math.Tanh(x);
            return 1.0d - y * y;
        }

        public double Derivative2Function(double y) => 1.0d - y * y;
    }
}
