using System.Collections.Generic;

namespace NN.Eva.Core.GeneticAlgorithm
{
    /// <summary>
    /// Error of a chromosome of the genetic algorithm. Before, it was computed by FitnessFunction in Models,
    /// which ran the network (Core) and wrote to Logger (Services)
    /// </summary>
    internal static class FitnessEvaluator
    {
        /// <summary>
        /// Error of the network on the training set: Σ(right answer − output)² over all outputs and examples,
        /// divided by the number of examples. The lower the better.
        /// PositiveInfinity if the error is not a number (NaN would be sorted before every number, i.e. as the best error).
        /// The lengths of the input vectors must be checked by the caller
        /// </summary>
        public static double CalculateError(NeuralNetworkGeneticAlg network, IList<double[]> inputDatasets, IList<double[]> outputDatasets)
        {
            double sum = 0;

            for (int i = 0; i < inputDatasets.Count; i++)
            {
                double[] netResult = network.Compute(inputDatasets[i]);
                double[] rightAnswers = outputDatasets[i];

                for (int k = 0; k < netResult.Length; k++)
                {
                    double delta = rightAnswers[k] - netResult[k];
                    sum += delta * delta;
                }
            }

            double value = sum / outputDatasets.Count;

            return double.IsNaN(value) ? double.PositiveInfinity : value;
        }
    }
}
