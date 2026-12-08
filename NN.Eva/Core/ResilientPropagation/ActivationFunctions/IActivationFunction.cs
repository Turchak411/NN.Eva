namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public interface IActivationFunction
    {
        double ActivationFunction(double x);

        double DerivativeFunction(double x);

        double Derivative2Function(double y);
    }
}
