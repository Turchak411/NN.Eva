using System;
using System.Collections.Generic;
using NN.Eva.Core;
using NN.Eva.Models;

namespace NN.Eva.Services.WeightsGenerator
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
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

        /// <summary>
        /// Zero weights of all neurons. Before, it had its own copy of the loops over the layers
        /// </summary>
        public List<double> GenerateEmptyWeightsVector(NetworkStructure networkStructure)
        {
            return new List<double>(new double[NetworkParameters.GetWeightsCount(networkStructure.InputVectorLength, networkStructure.NeuronsByLayers)]);
        }

        /// <summary>
        /// Clear memory: weights by Xavier/Glorot initialization (see GetXavierLimit), biases 0.
        /// Before, every weight was uniform in [-0.5, 0.5) whatever the number of inputs (a wide input saturated the sigmoid),
        /// and every bias was 0.5 · (-1)
        /// </summary>
        public void GenerateMemory(int inputVectorLength, int[] netScheme, string filePath)
        {
            GenerateMemory(inputVectorLength, netScheme, filePath, RandomFactory.Create());
        }

        /// <summary>
        /// Clear memory with the weights from the generator (a seeded one gives the same file)
        /// </summary>
        internal void GenerateMemory(int inputVectorLength, int[] netScheme, string filePath, Random rnd)
        {
            var networkStructure = new NetworkStructure { InputVectorLength = inputVectorLength, NeuronsByLayers = netScheme };

            // The weights in the order of the memory file, then zero biases (see NetworkParameters.ToVector).
            // Before, this method had its own copy of the loops of GenerateWeightsVector and of the writer of the memory file:
            List<double> parameters = GenerateWeightsVector(networkStructure, rnd);
            parameters.AddRange(new double[NetworkParameters.GetVectorLength(inputVectorLength, netScheme) - parameters.Count]);

            // Atomically: a stopped generation does not leave a cut clear memory (see FileManager.WriteMemoryFile).
            // A bias b = 0 is written as offsetValue 1, offsetWeight 0 (as before)
            NetworkParameters.FromVector(parameters, networkStructure).Save(filePath);
        }

        /// <summary>
        /// Weights of a layer are uniform in [-limit, limit], limit = √(6 / (inputs + neurons)) -
        /// Xavier/Glorot initialization for the sigmoid and tanh: the weighted sum does not saturate the activation function
        /// however many inputs the layer has (for 784 inputs and 256 neurons limit ≈ 0.076)
        /// </summary>
        internal static double GetXavierLimit(int inputsCount, int neuronsCount)
        {
            return Math.Sqrt(6.0 / (inputsCount + neuronsCount));
        }

        private static double GenerateValue(Random rnd, double limit)
        {
            return (rnd.NextDouble() * 2.0 - 1.0) * limit;
        }
    }
}
