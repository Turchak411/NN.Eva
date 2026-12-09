using System;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationSigmoid : IActivationFunction
    {
        public double Alpha { get; set; } = 2;

        public double ActivationFunction(double x) => 1 / (1 + Math.Exp(-Alpha * x));

        public double DerivativeFunction(double x)
        {
            double y = ActivationFunction(x);
            return Alpha * y * (1 - y);
        }

        public double Derivative2Function(double y) => Alpha * y * (1 - y);
    }
}
