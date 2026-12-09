
namespace NN.Eva.Models
{
    /// <summary>
    /// Activation function of the network (NetworkStructure.ActivationFunction)
    /// </summary>
    public enum ActivationFunction
    {
        /// <summary>
        /// 1 / (1 + e^(-αx)), output in (0, 1); α - NetworkStructure.Alpha
        /// </summary>
        Sigmoid,

        /// <summary>
        /// Hyperbolic tangent, output in (-1, 1)
        /// </summary>
        Th,

        /// <summary>
        /// ln(1 + e^x), output in (0, +∞)
        /// </summary>
        SoftPlus
    }
}
