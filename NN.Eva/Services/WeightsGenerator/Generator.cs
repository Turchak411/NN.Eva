using System;
using System.IO;
using System.Collections.Generic;
using NN.Eva.Models;

namespace NN.Eva.Services.WeightsGenerator
{
    public class Generator
    {
        /// <summary>
        /// Random weights of all neurons (Xavier/Glorot initialization, see GetXavierLimit)
        /// </summary>
        public List<double> GenerateWeightsVector(NetworkStructure networkStructure, Random rnd)
        {
            List<double> weightsInVectors = new List<double>();

            for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                int inputsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];
                double limit = GetXavierLimit(inputsCount, networkStructure.NeuronsByLayers[i]);

                for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                {
                    for (int j = 0; j < inputsCount; j++)
                    {
                        weightsInVectors.Add(GenerateValue(rnd, limit));
                    }
                }
            }

            return weightsInVectors;
        }

        public List<double> GenerateEmptyWeightsVector(NetworkStructure networkStructure)
        {
            List<double> weightsInVectors = new List<double>();

            // Generate input weights:
            for (int i = 0; i < networkStructure.NeuronsByLayers[0]; i++)
            {
                for (int k = 0; k < networkStructure.InputVectorLength; k++)
                {
                    weightsInVectors.Add(0);
                }
            }

            // Generate other network neuron's weights:
            for (int i = 1; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                {
                    for (int j = 0; j < networkStructure.NeuronsByLayers[i - 1]; j++)
                    {
                        weightsInVectors.Add(0);
                    }
                }
            }

            return weightsInVectors;
        }

        /// <summary>
        /// Clear memory: weights by Xavier/Glorot initialization (see GetXavierLimit), biases 0.
        /// Before, every weight was uniform in [-0.5, 0.5) whatever the number of inputs (a wide input saturated the sigmoid),
        /// and every bias was 0.5 · (-1)
        /// </summary>
        public void GenerateMemory(int inputVectorLength, int[] netScheme, string filePath)
        {
            Random rnd = RandomFactory.Create();

            // Atomically: a stopped generation does not leave a cut clear memory (see FileManager.WriteMemoryFile)
            FileManager.WriteMemoryFile(filePath, fileWriter =>
            {
                // Writing metadata of network:
                FileManager.WriteNetworkMetadata(fileWriter, inputVectorLength, netScheme);

                // Writing memory:
                for (int i = 0; i < netScheme.Length; i++)
                {
                    int inputsCount = i == 0 ? inputVectorLength : netScheme[i - 1];
                    double limit = GetXavierLimit(inputsCount, netScheme[i]);

                    for (int k = 0; k < netScheme[i]; k++)
                    {
                        // Bias b = offsetValue · offsetWeight = 0:
                        FileManager.WriteNeuronMetadata(fileWriter, i, k, InitialBiasOffsetValue, InitialBiasOffsetWeight);

                        GenerateValueRow(fileWriter, inputsCount, limit, rnd);
                    }
                }
            });
        }

        /// <summary>
        /// Bias of a neuron in the clear memory: offsetValue · offsetWeight = 0
        /// </summary>
        internal const double InitialBiasOffsetValue = 1.0;

        internal const double InitialBiasOffsetWeight = 0.0;

        /// <summary>
        /// Weights of a layer are uniform in [-limit, limit], limit = √(6 / (inputs + neurons)) -
        /// Xavier/Glorot initialization for the sigmoid and tanh: the weighted sum does not saturate the activation function
        /// however many inputs the layer has (for 784 inputs and 256 neurons limit ≈ 0.076)
        /// </summary>
        internal static double GetXavierLimit(int inputsCount, int neuronsCount)
        {
            return Math.Sqrt(6.0 / (inputsCount + neuronsCount));
        }

        private void GenerateValueRow(TextWriter fileWriter, int valuesRowLength, double limit, Random rnd)
        {
            for (int i = 0; i < valuesRowLength; i++)
            {
                FileManager.WriteMemoryValue(fileWriter, GenerateValue(rnd, limit));
            }

            fileWriter.WriteLine();
        }

        private double GenerateValue(Random rnd, double limit)
        {
            return (rnd.NextDouble() * 2.0 - 1.0) * limit;
        }
    }
}
