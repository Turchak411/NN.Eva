using System;
using System.Collections.Generic;
using NN.Eva.Core.GeneticAlgorithm;

namespace NN.Eva.Models.GeneticAlgorithm
{
    /// <summary>
    /// Error of a chromosome of the genetic algorithm. The algorithm no longer uses this class: the error is computed in Core
    /// (before, this model ran the network and wrote to Logger)
    /// </summary>
    [Obsolete("The genetic algorithm no longer uses FitnessFunction: a model does not run the network. Use ServiceEvaNN.Train with TrainingAlgorithmType.GeneticAlg. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class FitnessFunction
    {
        /// <summary>
        /// Error of the network on the training set: Σ(right answer − output)² over all outputs and examples,
        /// divided by the number of examples. The lower the better.
        /// PositiveInfinity if the network could not handle the data or the error is not a number
        /// (before, such a network got 0 - the best value)
        /// </summary>
        public double Value { get; private set; } = double.PositiveInfinity;

        /// <summary>
        /// Chromosome index in generation
        /// </summary>
        public int ChromosomeIndex { get; set; }

        /// <param name="unsafeMode">Ignored: the lengths of the input vectors are always checked</param>
        /// <remarks>A wrong length of an input vector gives PositiveInfinity. Before, it was also logged as an error</remarks>
        public void CalculateValue(NeuralNetworkGeneticAlg network, List<double[]> inputDatasets, List<double[]> outputDatasets, bool unsafeMode)
        {
            int inputVectorLength = network.InputVectorLength;

            foreach (double[] inputSet in inputDatasets)
            {
                if (inputSet.Length != inputVectorLength)
                {
                    Value = double.PositiveInfinity;
                    return;
                }
            }

            Value = FitnessEvaluator.CalculateError(network, inputDatasets, outputDatasets);
        }
    }
}
