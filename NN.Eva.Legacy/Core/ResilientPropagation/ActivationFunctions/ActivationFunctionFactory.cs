using NN.Eva.Models;

namespace NN.Eva.Core.ResilientPropagation.ActivationFunctions
{
    /// <summary>
    /// The only implementation of the activation functions: BProp, RProp and the genetic algorithm take the function
    /// selected by the ActivationFunction value from here (before, BProp and the genetic algorithm had their own switch
    /// with sigmoid derivatives only, RProp - IActivationFunction)
    /// </summary>
    internal static class ActivationFunctionFactory
    {
        /// <param name="type">Activation function of the network</param>
        /// <param name="alpha">Slope of the sigmoid; Th and SoftPlus do not use it (as before)</param>
        public static IActivationFunction Create(ActivationFunction type, double alpha)
        {
            switch (type)
            {
                case ActivationFunction.Th:
                    return new ActivationHyperbolicTangent();
                case ActivationFunction.SoftPlus:
                    return new ActivationSoftPlus();
                case ActivationFunction.Sigmoid:
                default:
                    return new ActivationSigmoid { Alpha = alpha };
            }
        }

        public static IActivationFunction Create(NetworkStructure networkStructure)
        {
            return Create(networkStructure.ActivationFunction, networkStructure.Alpha);
        }
    }
}
