using System;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Training without allocations on every example (6.4 - BProp, 6.5 - RProp)
    /// </summary>
    public class UnitTestTrainingAllocations
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 20, NeuronsByLayers = new[] { 32, 16, 3 } };

        private static NetworkMemory CreateMemory(int seed)
        {
            var rnd = new Random(seed);
            var memory = new NetworkMemory("test", Structure);

            for (int layer = 0; layer < Structure.NeuronsByLayers.Length; layer++)
            {
                int inputsCount = layer == 0 ? Structure.InputVectorLength : Structure.NeuronsByLayers[layer - 1];

                for (int neuron = 0; neuron < Structure.NeuronsByLayers[layer]; neuron++)
                {
                    double[] weights = Enumerable.Range(0, inputsCount).Select(_ => rnd.NextDouble() - 0.5).ToArray();
                    memory.Add(layer, neuron, new NeuronMemory(1, rnd.NextDouble() - 0.5, weights));
                }
            }

            return memory;
        }

        private static double[][] CreateSets(int count, int length, int seed)
        {
            var rnd = new Random(seed);

            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, length).Select(__ => rnd.NextDouble()).ToArray()).ToArray();
        }

        /// <summary>
        /// Allocations of the action may only be a constant (the runtime allocates a little once, e.g. for the tiered JIT):
        /// an allocation on every one of 500 examples would take at least 500 · 24 bytes
        /// </summary>
        private const long MaxAllocatedBytes = 1000;

        private const int ExamplesCount = 500;

        private static long MeasureAllocatedBytes(Action action)
        {
            GC.GetAllocatedBytesForCurrentThread();
            long before = GC.GetAllocatedBytesForCurrentThread();

            action();

            return GC.GetAllocatedBytesForCurrentThread() - before;
        }

        [Test]
        public void BProp_TeachBProp_DoesNotAllocate()
        {
            var network = new NeuralNetwork(CreateMemory(1), Structure);
            double[][] inputs = CreateSets(ExamplesCount, 20, 2);
            double[][] outputs = CreateSets(ExamplesCount, 3, 3);

            // Warming up (JIT):
            network.TeachBProp(inputs[0], outputs[0], 0.1);

            long allocated = MeasureAllocatedBytes(() =>
            {
                for (int i = 0; i < inputs.Length; i++)
                {
                    network.TeachBProp(inputs[i], outputs[i], 0.1);
                }
            });

            // Before: 1296 bytes per example for 20-32-16-1
            ClassicAssert.Less(allocated, MaxAllocatedBytes);
        }

        [Test]
        public void RProp_Train_DoesNotAllocate()
        {
            var network = new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, CreateMemory(1));
            double[][] inputs = CreateSets(ExamplesCount, 20, 2);
            double[][] outputs = CreateSets(ExamplesCount, 3, 3);

            network.Train(inputs, outputs);

            long allocated = MeasureAllocatedBytes(() => network.Train(inputs, outputs));

            // Before: about 6000 bytes per example (LINQ in the error calculation, new arrays in the forward pass)
            ClassicAssert.Less(allocated, MaxAllocatedBytes);
        }

        [Test]
        public void BProp_SameAsStepByStepPublicMethods()
        {
            var network = new NeuralNetwork(CreateMemory(4), Structure);
            var reference = new StepByStepNetwork(CreateMemory(4), Structure);
            double[][] inputs = CreateSets(30, 20, 5);
            double[][] outputs = CreateSets(30, 3, 6);

            for (int epoch = 0; epoch < 3; epoch++)
            {
                for (int i = 0; i < inputs.Length; i++)
                {
                    network.TeachBProp(inputs[i], outputs[i], 0.2);
                    reference.TeachStepByStep(inputs[i], outputs[i], 0.2);
                }
            }

            // The same operations in the same order: the results are equal exactly
            foreach (double[] input in CreateSets(5, 20, 7))
            {
                CollectionAssert.AreEqual(reference.HandleUnsafe(input), network.HandleUnsafe(input));
            }
        }

        /// <summary>
        /// BProp step as before: by the public methods of the layers, with arrays of weights, errors and answers
        /// </summary>
        private sealed class StepByStepNetwork : NeuralNetwork
        {
            public StepByStepNetwork(NetworkMemory memory, NetworkStructure structure) : base(memory, structure) { }

            public void TeachStepByStep(double[] data, double[] rightAnswers, double learnSpeed)
            {
                double[] tempData = data;

                foreach (Layer layer in _layerList)
                {
                    tempData = layer.Handle(tempData);
                }

                _layerList[_layerList.Length - 1].CalcErrorAsOut(rightAnswers);

                for (int i = _layerList.Length - 2; i >= 0; i--)
                {
                    _layerList[i].CalcErrorAsHidden(_layerList[i + 1].GetWeights(), _layerList[i + 1].GetNeuronErrors());
                }

                double[] answersFromPrevLayer = data;

                foreach (Layer layer in _layerList)
                {
                    layer.ChangeWeightsBProp(learnSpeed, answersFromPrevLayer);
                    answersFromPrevLayer = layer.GetLastAnswers();
                }
            }
        }
    }
}
