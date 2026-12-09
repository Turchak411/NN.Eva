using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// Activation function Tangent
    /// Its output is in the range [-1, 1] and it is output.
    /// https://ru.wikipedia.org/wiki/Функция_активации
    /// </summary>
    [Obsolete("ActivationTangent duplicates ActivationHyperbolicTangent and does not implement IActivationFunction. " +
              "Use ActivationHyperbolicTangent; ActivationTangent will be removed in 2.0")]
    public class ActivationTangent
    {
        /// <summary>
        /// Before, (e^2x - 1) / (e^2x + 1) gave NaN for x > ~354
        /// </summary>
        public double ActivationFunction(double x) => Math.Tanh(x);

        /// <summary>
        /// Before: 1 - √x
        /// </summary>
        public double DerivativeFunction(double x)
        {
            double y = Math.Tanh(x);
            return 1 - y * y;
        }

        /// <summary>
        /// Before: 1 - √y
        /// </summary>
        public double Derivative2Function(double y) => 1 - y * y;
    }
}
