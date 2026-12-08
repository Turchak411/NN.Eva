using System;
using System.Collections.Generic;
using NN.Eva.Models;

namespace NN.Eva.Core.GeneticAlgorithm
{
    public class NeuralNetworkGeneticAlg
    {
        public List<LayerGeneticAlg> LayerList { get; set; } = new List<LayerGeneticAlg>();

        /// <summary>
        /// Network from weights only: every bias is the constant 0.5 · (-1), the activation function - sigmoid with α = 1 (as before).
        /// The genetic algorithm uses FromChromosome: there the biases are trained too
        /// </summary>
        public NeuralNetworkGeneticAlg(List<double> weights, NetworkStructure networkStructure)
            : this(weights, networkStructure, false) { }

        /// <summary>
        /// Network from a chromosome (weights, then biases - see Chromosome) with the activation function and Alpha
        /// of the structure: it computes the same function as BProp and RProp networks with the same memory
        /// </summary>
        internal static NeuralNetworkGeneticAlg FromChromosome(List<double> chromosome, NetworkStructure networkStructure)
        {
            Chromosome.CheckLength(chromosome, networkStructure);

            return new NeuralNetworkGeneticAlg(chromosome, networkStructure, true);
        }

        private NeuralNetworkGeneticAlg(List<double> weights, NetworkStructure networkStructure, bool withBiases)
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

            // The biases follow all weights (index = weights count):
            int biasesStart = index;

            for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                if (withBiases)
                {
                    LayerList.Add(new LayerGeneticAlg(weightOnLayers[i], weights, networkStructure.NeuronsByLayers[i], biasesStart,
                                                      networkStructure.ActivationFunction, networkStructure.Alpha));
                    biasesStart += networkStructure.NeuronsByLayers[i];
                }
                else
                {
                    LayerList.Add(new LayerGeneticAlg(weightOnLayers[i], weights, networkStructure.NeuronsByLayers[i]));
                }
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
            if (data.Length != LayerList[0].GetWeights()[0].Length)
            {
                errorText = String.Format("Expected by network input-vector length: {0}\nInputed data-vector length: {1}", LayerList[0].GetWeights()[0].Length, data.Length);
                return null;
            }

            double[] tempData = data;

            for (int i = 0; i < LayerList.Count; i++)
            {
                tempData = LayerList[i].Handle(tempData);
            }

            // There is one double value at the last handle
            return tempData;
        }

        /// <summary>
        /// Handling data without vector's length check
        /// </summary>
        /// <param name="data"></param>
        /// <returns></returns>
        public double[] HandleUnsafe(double[] data)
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
