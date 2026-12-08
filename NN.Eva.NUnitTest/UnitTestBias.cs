using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// BProp, RProp and the genetic algorithm read, use and save the same bias b = offsetValue · offsetWeight (4.4)
    /// and the same activation function of the structure (4.3)
    /// </summary>
    public class UnitTestBias
    {
        private static readonly double[][] Inputs =
        {
            new double[] { 0.1, 0.9, -0.4 },
            new double[] { 1.0, 0.0, 0.5 },
            new double[] { -0.7, 0.3, 0.2 }
        };

        private string _folder;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "BiasTest");

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            Directory.CreateDirectory(_folder);
        }

        private static NetworkStructure CreateStructure(ActivationFunction activationFunction, double alpha)
        {
            return new NetworkStructure
            {
                InputVectorLength = 3,
                NeuronsByLayers = new[] { 4, 2 },
                Alpha = alpha,
                ActivationFunction = activationFunction
            };
        }

        /// <summary>
        /// Memory with different offset values and weights for every neuron (as after BProp training: offsetValue = 0.5)
        /// </summary>
        private string WriteMemory(NetworkStructure structure)
        {
            string path = Path.Combine(_folder, "memory.txt");
            Random rnd = new Random(7);

            using (StreamWriter writer = new StreamWriter(path))
            {
                FileManager.WriteNetworkMetadata(writer, structure.InputVectorLength, structure.NeuronsByLayers);

                for (int i = 0; i < structure.NeuronsByLayers.Length; i++)
                {
                    int inputsCount = i == 0 ? structure.InputVectorLength : structure.NeuronsByLayers[i - 1];

                    for (int k = 0; k < structure.NeuronsByLayers[i]; k++)
                    {
                        FileManager.WriteNeuronMetadata(writer, i, k, 0.5, rnd.NextDouble() * 4 - 2);

                        for (int j = 0; j < inputsCount; j++)
                        {
                            FileManager.WriteMemoryValue(writer, rnd.NextDouble() * 2 - 1);
                        }

                        writer.WriteLine();
                    }
                }
            }

            return path;
        }

        private static double[] HandleBProp(NetworkMemory memory, NetworkStructure structure, double[] input)
        {
            string errorText = "";
            return new NeuralNetwork(memory, structure).Handle(input, ref errorText);
        }

        private static void AssertSameOutputs(double[] expected, double[] actual, string message)
        {
            ClassicAssert.AreEqual(expected.Length, actual.Length, message);

            for (int i = 0; i < expected.Length; i++)
            {
                ClassicAssert.AreEqual(expected[i], actual[i], 1e-12, message);
            }
        }

        [TestCase(ActivationFunction.Sigmoid, 1.0)]
        [TestCase(ActivationFunction.Sigmoid, 2.0)]
        [TestCase(ActivationFunction.Th, 1.0)]
        [TestCase(ActivationFunction.SoftPlus, 1.0)]
        public void SameMemory_SameOutputsInAllAlgorithms(ActivationFunction activationFunction, double alpha)
        {
            NetworkStructure structure = CreateStructure(activationFunction, alpha);
            NetworkMemory memory = FileManager.ReadMemoryFile(WriteMemory(structure));

            var rprop = new NeuralNetworkRProp(ActivationFunctionFactory.Create(structure), structure, memory);
            var geneticAlg = NeuralNetworkGeneticAlg.FromChromosome(Chromosome.FromMemory(memory, structure), structure);

            foreach (double[] input in Inputs)
            {
                double[] bprop = HandleBProp(memory, structure, input);

                // Before: RProp took offsetWeight as the bias (twice the BProp one for offsetValue = 0.5),
                // the genetic algorithm - the constant 0.5 · (-1) and the sigmoid without Alpha
                AssertSameOutputs(bprop, rprop.Compute(input), "RProp");

                string errorText = "";
                AssertSameOutputs(bprop, geneticAlg.Handle(input, ref errorText), "Genetic algorithm");
            }
        }

        [Test]
        public void SavedByEveryAlgorithm_SameNetwork()
        {
            NetworkStructure structure = CreateStructure(ActivationFunction.Sigmoid, 1.0);
            NetworkMemory memory = FileManager.ReadMemoryFile(WriteMemory(structure));

            string bpropPath = Path.Combine(_folder, "bprop.txt");
            string rpropPath = Path.Combine(_folder, "rprop.txt");
            string geneticAlgPath = Path.Combine(_folder, "ga.txt");

            new NeuralNetwork(memory, structure).SaveMemory(bpropPath, structure);
            new NeuralNetworkRProp(ActivationFunctionFactory.Create(structure), structure, memory).SaveMemory(rpropPath, structure);
            Chromosome.Save(Chromosome.FromMemory(memory, structure), structure, geneticAlgPath);

            foreach (double[] input in Inputs)
            {
                double[] original = HandleBProp(memory, structure, input);

                foreach (string path in new[] { bpropPath, rpropPath, geneticAlgPath })
                {
                    // Before, the genetic algorithm saved every bias as 0.5 and -1
                    AssertSameOutputs(original, HandleBProp(FileManager.ReadMemoryFile(path), structure, input), Path.GetFileName(path));
                }
            }
        }

        [Test]
        public void BProp_BiasLearnedAsWeightOfInputOne()
        {
            var neuron = new Neuron(new[] { 0.2, -0.4 }, 0.5, -1.0, ActivationFunction.Sigmoid, 1.0);
            double[] input = { 0.3, 0.6 };
            double learnSpeed = 0.1;

            ClassicAssert.AreEqual(-0.5, neuron.Bias, 1e-15, "b = offsetValue · offsetWeight");

            neuron.Handle(input);
            neuron.CalcErrorForOutNeuron(1.0);
            neuron.ChangeWeightsBProp(learnSpeed, input);

            // ∂z/∂b = 1: before, offsetWeight changed by learnSpeed · error, so b changed by 0.5 · learnSpeed · error
            ClassicAssert.AreEqual(-0.5 + learnSpeed * neuron.Error, neuron.Bias, 1e-15);
        }

        [Test]
        public void Chromosome_HasWeightsThenBiases()
        {
            NetworkStructure structure = CreateStructure(ActivationFunction.Sigmoid, 1.0);
            NetworkMemory memory = FileManager.ReadMemoryFile(WriteMemory(structure));

            var chromosome = Chromosome.FromMemory(memory, structure);

            ClassicAssert.AreEqual(3 * 4 + 4 * 2, Chromosome.WeightsCount(structure));
            ClassicAssert.AreEqual(3 * 4 + 4 * 2 + 4 + 2, chromosome.Count);

            NeuronMemory lastNeuron = memory.GetNeuron(1, 1);
            ClassicAssert.AreEqual(lastNeuron.OffsetValue * lastNeuron.OffsetWeight, chromosome.Last(), 1e-15);
            CollectionAssert.AreEqual(memory.GetNeuron(0, 0).Weights, chromosome.Take(3));

            Assert.Throws<ArgumentException>(() => NeuralNetworkGeneticAlg.FromChromosome(chromosome.Take(20).ToList(), structure));
        }
    }
}
