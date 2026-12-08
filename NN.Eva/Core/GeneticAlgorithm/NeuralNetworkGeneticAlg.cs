using System;
using System.Globalization;
using System.Collections.Generic;
using NN.Eva.Models;

namespace NN.Eva.Core.GeneticAlgorithm
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class NeuralNetworkGeneticAlg
    {
        public List<LayerGeneticAlg> LayerList { get; set; } = new List<LayerGeneticAlg>();

        /// <summary>
        /// Network from weights only: every bias is the constant 0.5 · (-1), the activation function - sigmoid with α = 1 (as before).
        /// The genetic algorithm uses FromChromosome: there the biases are trained too
        /// </summary>
        public NeuralNetworkGeneticAlg(List<double> weights, NetworkStructure networkStructure)
        {
            List<(int, int)> weightOnLayers = new List<(int, int)>();

            int index = 0;

            // Calculate weights count for the first layer:
            int countOfWeightsFirstLayer = networkStructure.NeuronsByLayers[0] * networkStructure.InputVectorLength;
            weightOnLayers.Add((index, countOfWeightsFirstLayer));
            index += countOfWeightsFirstLayer;

            // Calculate weights count for the other layers:
            for (int i = 1; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                int countOfWeights = networkStructure.NeuronsByLayers[i] * networkStructure.NeuronsByLayers[i - 1];
                weightOnLayers.Add((index, countOfWeights));
                index += countOfWeights;
            }

            for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                LayerList.Add(new LayerGeneticAlg(weightOnLayers[i], weights, networkStructure.NeuronsByLayers[i]));
            }
        }

        /// <summary>
        /// Network from a chromosome (weights, then biases - see NetworkParameters.ToVector) with the activation function
        /// and Alpha of the structure: it computes the same function as BProp and RProp networks with the same parameters
        /// </summary>
        /// <exception cref="ArgumentException">The length of the chromosome does not match the structure</exception>
        internal static NeuralNetworkGeneticAlg FromChromosome(List<double> chromosome, NetworkStructure networkStructure)
        {
            return new NeuralNetworkGeneticAlg(NetworkParameters.FromVector(chromosome, networkStructure), networkStructure);
        }

        /// <summary>
        /// Network with the parameters (the arrays are taken, not copied) and the activation function and Alpha of the structure
        /// </summary>
        internal NeuralNetworkGeneticAlg(NetworkParameters parameters, NetworkStructure networkStructure)
        {
            for (int i = 0; i < parameters.LayersCount; i++)
            {
                LayerList.Add(new LayerGeneticAlg(parameters.Weights[i], parameters.Biases[i],
                                                  networkStructure.ActivationFunction, networkStructure.Alpha));
            }
        }

        /// <summary>
        /// Handling data
        /// </summary>
        /// <param name="data"></param>
        /// <param name="errorText"></param>
        /// <returns></returns>
        public double[] Handle(double[] data, ref string errorText)
        {
            // Check for non equaling of input length of data and network's receptors:
            if (data.Length != InputVectorLength)
            {
                errorText = String.Format(CultureInfo.InvariantCulture, "Expected by network input-vector length: {0}\nInputed data-vector length: {1}", InputVectorLength, data.Length);
                return null;
            }

            return Compute(data);
        }

        /// <summary>
        /// Length of the input vector: the count of the weights of a neuron of the first layer
        /// </summary>
        internal int InputVectorLength => LayerList[0].GetWeights()[0].Length;

        /// <summary>
        /// Handling data without vector's length check
        /// </summary>
        /// <param name="data"></param>
        /// <returns></returns>
        [Obsolete("The \"unsafe mode\" is removed: the length check costs nothing. Use Handle. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public double[] HandleUnsafe(double[] data)
        {
            return Compute(data);
        }

        /// <summary>
        /// Forward pass without the length check (the caller has checked it).
        /// Before, Handle and HandleUnsafe had their own copies of it
        /// </summary>
        internal double[] Compute(double[] data)
        {
            double[] tempData = data;

            for (int i = 0; i < LayerList.Count; i++)
            {
                tempData = LayerList[i].Handle(tempData);
            }

            // There is one double value at the last handle
            return tempData;
        }
    }
}
