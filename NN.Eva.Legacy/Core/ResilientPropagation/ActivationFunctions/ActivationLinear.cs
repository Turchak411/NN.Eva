namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationLinear : IActivationFunction
    {
        public double ActivationFunction(double x) => x;

        public double DerivativeFunction(double x) => 1;

        public double Derivative2Function(double y) => 1;
    }
}
