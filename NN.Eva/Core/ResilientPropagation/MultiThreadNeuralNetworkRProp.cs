using System;
using System.Threading.Tasks;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Core.ResilientPropagation.Layers;
using NN.Eva.Models;

namespace NN.Eva.Core.ResilientPropagation
{
    /// <summary>
    /// RProp network that computes the gradient of an epoch in parallel.
    /// The training set is split into blocks; every block has its own activations, errors and gradients,
    /// so threads never write to shared state. Block gradients are summed in a fixed order,
    /// therefore the result is reproducible and does not depend on the number of threads.
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class MultiThreadNeuralNetworkRProp : NeuralNetworkRProp
    {
        /// <summary>
        /// Maximal number of blocks of one epoch. The split depends only on the dataset size,
        /// not on the number of processors, to keep the result reproducible on any machine.
        /// </summary>
        private const int MaxBlocksCount = 32;

        private BlockState[] _blocks = Array.Empty<BlockState>();

        public MultiThreadNeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure) : base(
            function, networkStructure)
        {
        }

        internal MultiThreadNeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure, NetworkMemory memory) : base(
            function, networkStructure, memory)
        {
        }

        /// <summary>
        /// Network with the parameters of another network (see NeuralNetworkRProp)
        /// </summary>
        internal MultiThreadNeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure, NetworkParameters parameters) : base(
            function, networkStructure, parameters)
        {
        }

        /// <summary>
        /// Train network
        /// </summary>
        /// <param name="input"></param>
        /// <param name="output"></param>
        /// <returns>Mean error of the epoch (half of the squared error, as in NeuralNetworkRProp)</returns>
        public override double Train(double[][] input, double[][] output)
        {
            int samplesCount = input.Length;
            int blocksCount = Math.Min(MaxBlocksCount, samplesCount);
            EnsureBlocks(blocksCount);

            // Assume that all network neurons have the same activation function
            IActivationFunction function = Layers[0].Neurons[0].ActivationFunction;

            // 1. Each block processes its own range of samples and writes only to its own buffers.
            //    Weights and thresholds are only read here, they change in UpdateNetwork() after the loop.
            Parallel.For(0, blocksCount, blockIndex =>
            {
                BlockState block = _blocks[blockIndex];
                block.Reset();

                int start = (int)((long)samplesCount * blockIndex / blocksCount);
                int end = (int)((long)samplesCount * (blockIndex + 1) / blocksCount);

                for (int i = start; i < end; i++)
                {
                    Forward(block, input[i], function);
                    block.Error += CalculateBlockError(block, output[i], function);
                    AccumulateGradient(block, input[i]);
                }
            });

            // 2. Sum blocks in a fixed order (deterministic result):
            double error = 0.0;
            for (int b = 0; b < blocksCount; b++)
            {
                error += _blocks[b].Error;
            }

            SumBlockGradients(blocksCount);

            UpdateNetwork();
            return error / samplesCount;
        }

        /// <summary>
        /// Setting every step size of RProp to rate. The library does not call it: the step sizes are set
        /// by the constructor and kept between the parts of the training
        /// </summary>
        [Obsolete("The library does not use it: the step sizes are set by the constructor and kept between the parts of the training. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void Reset(double rate)
        {
            // Before, a copy of NeuralNetworkRProp.ResetUpdates
            ResetUpdates(rate);
        }

        /// <summary>
        /// Resets the gradient vector back to zero.
        /// </summary>
        protected override void ResetGradient()
        {
            // One loop: before, Parallel.For over the 3-4 layers cost more than clearing them
            for (int i = 0; i < WeightsDerivatives.Length; i++)
            {
                for (int j = 0; j < WeightsDerivatives[i].Length; j++)
                    Array.Clear(WeightsDerivatives[i][j], 0, WeightsDerivatives[i][j].Length);
                Array.Clear(ThresholdsDerivatives[i], 0, ThresholdsDerivatives[i].Length);
            }
        }

        #region Block computations

        /// <summary>
        /// Forward pass of one sample into block's activations (same arithmetic as NeuronRProp.Compute)
        /// </summary>
        private void Forward(BlockState block, double[] input, IActivationFunction function)
        {
            if (input.Length != Layers[0].InputsCount)
                throw new ArgumentException("Wrong length of the input vector.");

            double[] layerInput = input;

            for (int l = 0; l < Layers.Length; l++)
            {
                NeuronRProp[] neurons = Layers[l].Neurons;
                double[] activations = block.Activations[l];

                for (int n = 0; n < neurons.Length; n++)
                {
                    // The same forward pass as NeuronRProp.Compute, BProp and the genetic algorithm:
                    activations[n] = NetworkParameters.ComputeNeuron(function, neurons[n].Weights, neurons[n].Threshold, layerInput);
                }

                layerInput = activations;
            }
        }

        /// <summary>
        /// Backpropagation of the error of one sample into block's errors
        /// </summary>
        /// <returns>Half of the squared error of the sample</returns>
        private double CalculateBlockError(BlockState block, double[] desiredOutput, IActivationFunction function)
        {
            double sumOfSquaredErrors = 0.0;
            int layersCount = Layers.Length;

            // 1. Calculate error values for last layer first.
            double[] layerOutputs = block.Activations[layersCount - 1];
            double[] errors = block.Errors[layersCount - 1];

            for (int i = 0; i < errors.Length; i++)
            {
                double output = layerOutputs[i];
                double e = output - desiredOutput[i];
                errors[i] = e * function.Derivative2Function(output);
                sumOfSquaredErrors += e * e;
            }

            // 2. Calculate errors for all other layers
            for (int j = layersCount - 2; j >= 0; j--)
            {
                errors = block.Errors[j];
                layerOutputs = block.Activations[j];

                NeuronRProp[] nextNeurons = Layers[j + 1].Neurons;
                double[] nextErrors = block.Errors[j + 1];

                // For all neurons of this layer
                for (int i = 0; i < errors.Length; i++)
                {
                    double sum = 0.0;

                    // For all neurons of the next layer
                    for (int k = 0; k < nextErrors.Length; k++)
                        sum += nextErrors[k] * nextNeurons[k].Weights[i];

                    errors[i] = sum * function.Derivative2Function(layerOutputs[i]);
                }
            }

            return sumOfSquaredErrors / 2.0;
        }

        /// <summary>
        /// Adding the gradient of one sample to block's gradients
        /// </summary>
        private void AccumulateGradient(BlockState block, double[] input)
        {
            for (int l = 0; l < Layers.Length; l++)
            {
                double[] errors = block.Errors[l];
                double[] layerInput = l == 0 ? input : block.Activations[l - 1];
                double[][] layerWeightGradients = block.WeightGradients[l];
                double[] layerThresholdGradients = block.ThresholdGradients[l];

                for (int i = 0; i < errors.Length; i++)
                {
                    double[] neuronWeightGradients = layerWeightGradients[i];
                    double error = errors[i];

                    for (int j = 0; j < neuronWeightGradients.Length; j++)
                        neuronWeightGradients[j] += error * layerInput[j];

                    layerThresholdGradients[i] += error;
                }
            }
        }

        /// <summary>
        /// Writing the sum of block gradients to the network's derivatives.
        /// Neurons are processed in parallel, blocks are always added in the same order.
        /// </summary>
        private void SumBlockGradients(int blocksCount)
        {
            for (int l = 0; l < Layers.Length; l++)
            {
                double[][] layerWeightsDerivatives = WeightsDerivatives[l];
                double[] layerThresholdDerivatives = ThresholdsDerivatives[l];
                int layerIndex = l;

                Parallel.For(0, layerWeightsDerivatives.Length, i =>
                {
                    double[] neuronWeightDerivatives = layerWeightsDerivatives[i];
                    Array.Clear(neuronWeightDerivatives, 0, neuronWeightDerivatives.Length);
                    double thresholdDerivative = 0.0;

                    for (int b = 0; b < blocksCount; b++)
                    {
                        double[] blockWeightGradients = _blocks[b].WeightGradients[layerIndex][i];

                        for (int j = 0; j < neuronWeightDerivatives.Length; j++)
                            neuronWeightDerivatives[j] += blockWeightGradients[j];

                        thresholdDerivative += _blocks[b].ThresholdGradients[layerIndex][i];
                    }

                    layerThresholdDerivatives[i] = thresholdDerivative;
                });
            }
        }

        private void EnsureBlocks(int blocksCount)
        {
            if (_blocks.Length >= blocksCount)
                return;

            var blocks = new BlockState[blocksCount];
            Array.Copy(_blocks, blocks, _blocks.Length);

            for (int b = _blocks.Length; b < blocksCount; b++)
                blocks[b] = new BlockState(Layers);

            _blocks = blocks;
        }

        /// <summary>
        /// Buffers of one block: written by exactly one thread during an epoch
        /// </summary>
        private sealed class BlockState
        {
            public readonly double[][] Activations;
            public readonly double[][] Errors;
            public readonly double[][][] WeightGradients;
            public readonly double[][] ThresholdGradients;
            public double Error;

            public BlockState(LayerRProp[] layers)
            {
                Activations = new double[layers.Length][];
                Errors = new double[layers.Length][];
                WeightGradients = new double[layers.Length][][];
                ThresholdGradients = new double[layers.Length][];

                for (int l = 0; l < layers.Length; l++)
                {
                    int neuronsCount = layers[l].Neurons.Length;

                    Activations[l] = new double[neuronsCount];
                    Errors[l] = new double[neuronsCount];
                    ThresholdGradients[l] = new double[neuronsCount];
                    WeightGradients[l] = new double[neuronsCount][];

                    // Same size as NeuralNetworkRProp.WeightsDerivatives:
                    for (int n = 0; n < neuronsCount; n++)
                        WeightGradients[l][n] = new double[layers[l].InputsCount];
                }
            }

            public void Reset()
            {
                Error = 0.0;

                for (int l = 0; l < WeightGradients.Length; l++)
                {
                    for (int n = 0; n < WeightGradients[l].Length; n++)
                        Array.Clear(WeightGradients[l][n], 0, WeightGradients[l][n].Length);

                    Array.Clear(ThresholdGradients[l], 0, ThresholdGradients[l].Length);
                }
            }
        }

        #endregion
    }
}
