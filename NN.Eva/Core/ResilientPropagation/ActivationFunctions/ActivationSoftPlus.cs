using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// Activation function SoftPlus
    /// Its output is in the range [0, +] and it is output.
    /// https://ru.wikipedia.org/wiki/Функция_активации
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationSoftPlus : IActivationFunction
    {
        /// <summary>
        /// ln(1 + e^x) in the form that does not overflow: max(x, 0) + ln(1 + e^-|x|)
        /// (before, e^x was infinite for x > ~709)
        /// </summary>
        public double ActivationFunction(double x) => Math.Max(x, 0.0) + Math.Log(1 + Math.Exp(-Math.Abs(x)));

        public double DerivativeFunction(double x) => 1 / (1 + Math.Exp(-x));

        /// <summary>
        /// Derivative by the output y = f(x): e^y = 1 + e^x, so σ(x) = 1 - e^-y.
        /// Before, σ(y) was used
        /// </summary>
        public double Derivative2Function(double y) => 1 - Math.Exp(-y);
    }
}
