using System.Collections.Generic;
using System.Linq;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Services;

namespace NN.Eva.Models.GeneticAlgorithm
{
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

        public void CalculateValue(NeuralNetworkGeneticAlg network, List<double[]> inputDatasets, List<double[]> outputDatasets, bool unsafeMode)
        {
            List<double[]> netAnswers = new List<double[]>();

            if(unsafeMode)
            {
                netAnswers = inputDatasets.Select(network.HandleUnsafe).ToList();
            }
            else
            {
                for (int i = 0; i < inputDatasets.Count; i++)
                {
                    string handlingErrorText = "";

                    // Handling:
                    double[] netResult = network.Handle(inputDatasets[i], ref handlingErrorText);

                    if (netResult == null)
                    {
                        Logger.LogError(ErrorType.NonEqualsInputLengths, handlingErrorText);
                        Value = double.PositiveInfinity;
                        return;
                    }

                    netAnswers.Add(netResult);
                }
            }

            double value = RecalculateEpochError(netAnswers, outputDatasets);

            // NaN would be sorted before every number, i.e. as the best error:
            Value = double.IsNaN(value) ? double.PositiveInfinity : value;
        }

        private double RecalculateEpochError(List<double[]> netResultList, List<double[]> outputDatasets)
        {
            double sum = 0;

            for (int i = 0; i < netResultList.Count; i++)
            {
                for (int k = 0; k < netResultList[i].Length; k++)
                {
                    double delta = outputDatasets[i][k] - netResultList[i][k];
                    sum += delta * delta;
                }
            }

            return sum / outputDatasets.Count;
        }
    }
}
