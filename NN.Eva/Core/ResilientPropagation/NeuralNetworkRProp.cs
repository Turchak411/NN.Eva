using System;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Core.ResilientPropagation.Layers;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;

namespace NN.Eva.Core.ResilientPropagation
{
    /// <summary>
    /// Network trained by RProp.
    /// Thread safety: Compute does not change the network and can be called from several threads at once.
    /// Train and SaveMemory are not thread-safe: do not call them concurrently with each other or with Compute
    /// (Compute would see partially changed weights)
    /// </summary>
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class NeuralNetworkRProp
    {
        protected readonly LayerRProp[] Layers;

        private const double DeltaMax = 50.0;
        private const double DeltaMin = 1e-6;

        private const double EtaMinus = 0.5;
        private const double EtaPlus = 1.2;
        private const double LearningRate = 0.0125;
        
        private double[][] _neuronErrors;

        // update values, also known as deltas
        protected double[][][] WeightsUpdates;
        protected double[][] ThresholdsUpdates;

        // current and previous gradient values
        protected double[][][] WeightsDerivatives;
        protected double[][] ThresholdsDerivatives;

        protected double[][][] WeightsPreviousDerivatives;
        protected double[][] ThresholdsPreviousDerivatives;


        /// <summary>
        /// Network from memory.txt in the memory folder of the last created network
        /// </summary>
        public NeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure)
            : this(function, networkStructure, FileManager.ReadNetworkMemory(MemoryLocation.NetworkMemoryFileName)) { }

        /// <summary>
        /// Network from already loaded memory (the memory file is read once for all layers)
        /// </summary>
        /// <exception cref="System.IO.InvalidDataException">The memory does not match the structure (before, a wrong count of weights
        /// was found only when the network computed)</exception>
        internal NeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure, NetworkMemory memory)
            : this(function, networkStructure, NetworkParameters.FromMemory(memory, networkStructure)) { }

        /// <summary>
        /// Network with the parameters of another network: the trained BProp network, the memory file or the chromosome
        /// (before, RProp could start only from the memory file). The arrays are copied: training does not change the parameters
        /// </summary>
        /// <exception cref="ArgumentException">The parameters do not have the shape of the structure</exception>
        internal NeuralNetworkRProp(IActivationFunction function, NetworkStructure networkStructure, NetworkParameters parameters)
        {
            parameters.CheckMatches(networkStructure);

            Layers = new LayerRProp[parameters.LayersCount];

            for (int i = 0; i < Layers.Length; i++)
            {
                Layers[i] = new ActivationLayerRProp(networkStructure.NeuronsByLayers[i],
                    NetworkParameters.GetInputsCount(networkStructure, i), function);
                Layers[i].SetParameters(parameters.Weights[i], parameters.Biases[i]);
            }

            InitializationNetwork(Layers.Length);
        }

        /// <summary>
        /// Copy of the network's weights and biases
        /// </summary>
        internal NetworkParameters ExportParameters()
        {
            double[][][] weights = new double[Layers.Length][][];
            double[][] biases = new double[Layers.Length][];

            for (int i = 0; i < Layers.Length; i++)
            {
                NeuronRProp[] neurons = Layers[i].Neurons;

                weights[i] = new double[neurons.Length][];
                biases[i] = new double[neurons.Length];

                for (int j = 0; j < neurons.Length; j++)
                {
                    weights[i][j] = (double[])neurons[j].Weights.Clone();
                    biases[i][j] = neurons[j].Threshold;
                }
            }

            return new NetworkParameters(Layers[0].InputsCount, weights, biases);
        }


        private void InitializationNetwork(int layersCount)
        {
            _neuronErrors = new double[layersCount][];

            WeightsDerivatives = new double[layersCount][][];
            ThresholdsDerivatives = new double[layersCount][];

            WeightsPreviousDerivatives = new double[layersCount][][];
            ThresholdsPreviousDerivatives = new double[layersCount][];

            WeightsUpdates = new double[layersCount][][];
            ThresholdsUpdates = new double[layersCount][];

            // initialize errors, derivatives and steps
            for (int i = 0; i < Layers.Length; i++)
            {
                LayerRProp layer = Layers[i];
                int neuronsCount = layer.Neurons.Length;

                _neuronErrors[i] = new double[neuronsCount];

                WeightsDerivatives[i] = new double[neuronsCount][];
                WeightsPreviousDerivatives[i] = new double[neuronsCount][];
                WeightsUpdates[i] = new double[neuronsCount][];

                ThresholdsDerivatives[i] = new double[neuronsCount];
                ThresholdsPreviousDerivatives[i] = new double[neuronsCount];
                ThresholdsUpdates[i] = new double[neuronsCount];

                // for each neuron
                for (int j = 0; j < layer.Neurons.Length; j++)
                {
                    WeightsDerivatives[i][j] = new double[layer.InputsCount];
                    WeightsPreviousDerivatives[i][j] = new double[layer.InputsCount];
                    WeightsUpdates[i][j] = new double[layer.InputsCount];
                }
            }

            // intialize steps
            ResetUpdates(LearningRate);
        }

        /// <summary>
        /// Setting every step size of RProp to rate (MultiThreadNeuralNetworkRProp.Reset had its own copy of it)
        /// </summary>
        private protected void ResetUpdates(double rate)
        {
            foreach (var weight in WeightsUpdates)
            {
                for (int j = 0; j < weight.Length; j++)
                {
                    for (int k = 0; k < weight[j].Length; k++)
                    {
                        weight[j][k] = rate;
                    }
                }
            }

            foreach (var threshold in ThresholdsUpdates)
            {
                for (int j = 0; j < threshold.Length; j++)
                {
                    threshold[j] = rate;
                }
            }
        }

        public virtual double Train(double[][] input, double[][] output)
        {
            ResetGradient();
            double error = 0.0;
            for (int i = 0; i < input.Length; i++)
            {
                // compute the network's output (storing the outputs of the neurons for the gradient):
                ComputeForTraining(input[i]);

                // calculate network error
                error += CalculateError(output[i]);

                // calculate weights updates
                CalculateGradient(input[i]);
            }

            UpdateNetwork();

            return error / input.Length;
        }

        /// <summary>
        /// Output of the network. Does not change the network: can be called from several threads at once,
        /// but not concurrently with Train (before, it stored the outputs of the neurons, so a call from another thread
        /// during Train changed the outputs the gradient was calculated from)
        /// </summary>
        public double[] Compute(double[] input)
        {
            double[] current = input;

            for (int i = 0; i < Layers.Length; i++)
            {
                current = Layers[i].ComputeOutput(current);
            }

            return current;
        }

        /// <summary>
        /// Forward pass of training: the outputs of the neurons are stored for CalculateError and CalculateGradient.
        /// The layers write them to their buffers (before, new arrays were created on every example)
        /// </summary>
        private void ComputeForTraining(double[] input)
        {
            double[] current = input;

            for (int i = 0; i < Layers.Length; i++)
            {
                current = Layers[i].Forward(current);
            }
        }

        protected virtual void ResetGradient()
        {
            foreach (var weightDerivative in WeightsDerivatives)
            {
                foreach (var weight in weightDerivative)
                {
                    Array.Clear(weight, 0, weight.Length);
                }
            }

            foreach (var threshold in ThresholdsDerivatives)
            {
                Array.Clear(threshold, 0, threshold.Length);
            }
        }

        protected virtual double CalculateError(double[] desiredOutput)
        {
            double error = 0;
            int layersCount = Layers.Length;

            // assume, that all neurons of the network have the same activation function
            IActivationFunction function = Layers[0].Neurons[0].ActivationFunction;

            // calculate error values for the last layer first
            // (the layers are used as LayerRProp: before, "as ActivationLayerRProp" with "?." silently skipped
            // the loop for a layer of another type)
            NeuronRProp[] neurons = Layers[layersCount - 1].Neurons;
            double[] layerDerivatives = _neuronErrors[layersCount - 1];

            for (int i = 0; i < neurons.Length; i++)
            {
                double output = neurons[i].Output;

                double e = output - desiredOutput[i];
                layerDerivatives[i] = e * function.Derivative2Function(output);
                error += e * e;
            }

            // calculate error values for other layers
            for (int j = layersCount - 2; j >= 0; j--)
            {
                neurons = Layers[j].Neurons;
                layerDerivatives = _neuronErrors[j];

                NeuronRProp[] nextNeurons = Layers[j + 1].Neurons;
                double[] nextDerivatives = _neuronErrors[j + 1];

                // for all neurons of the layer
                for (int i = 0; i < neurons.Length; i++)
                {
                    // A loop instead of Select(...).Sum(), which created a delegate and an enumerator for every neuron:
                    double sum = 0;

                    for (int k = 0; k < nextNeurons.Length; k++)
                    {
                        sum += nextDerivatives[k] * nextNeurons[k].Weights[i];
                    }

                    layerDerivatives[i] = sum * function.Derivative2Function(neurons[i].Output);
                }
            }

            return error/2.0;
        }

        protected void UpdateNetwork()
        {
            // for each layer of the network
            for (int i = 0; i < Layers.Length; i++)
            {
                NeuronRProp[] neurons = Layers[i].Neurons;

                var layerWeightsUpdates = WeightsUpdates[i];
                var layerThresholdUpdates = ThresholdsUpdates[i];

                var layerWeightsDerivatives = WeightsDerivatives[i];
                var layerThresholdDerivatives = ThresholdsDerivatives[i];

                var layerPreviousWeightsDerivatives = WeightsPreviousDerivatives[i];
                var layerPreviousThresholdDerivatives = ThresholdsPreviousDerivatives[i];

                // for each neuron of the layer
                for (int layerNeuronIndex = 0; layerNeuronIndex < neurons.Length; layerNeuronIndex++)
                {
                    var neuron = neurons[layerNeuronIndex];

                    var neuronWeightUpdates = layerWeightsUpdates[layerNeuronIndex];
                    var neuronWeightDerivatives = layerWeightsDerivatives[layerNeuronIndex];
                    var neuronPreviousWeightDerivatives = layerPreviousWeightsDerivatives[layerNeuronIndex];

                    // for each weight of the neuron
                    for (int index = 0; index < neuron.InputsCount; index++)
                    {
                        UpdatedWeightPlus(neuronPreviousWeightDerivatives, neuronWeightDerivatives, 
                            neuronWeightUpdates, neuron, index);
                    }

                    UpdateThresholdPlus(layerPreviousThresholdDerivatives, layerThresholdDerivatives,
                        layerThresholdUpdates, neuron, layerNeuronIndex);
                }
            }
        }

        private static void UpdatedWeightPlus(double[] neuronPreviousWeightDerivatives, double[] neuronWeightDerivatives, 
            double[] neuronWeightUpdates, NeuronRProp neuron, int index)
        {
            int change = Sign(neuronPreviousWeightDerivatives[index] * neuronWeightDerivatives[index]);

            if (change > 0)
            {
                double delta = neuronWeightUpdates[index] * EtaPlus;
                delta = Math.Min(delta, DeltaMax);
                neuronWeightUpdates[index] = delta;
                neuron.Weights[index] -= Sign(neuronWeightDerivatives[index]) * delta;
                neuronPreviousWeightDerivatives[index] = neuronWeightDerivatives[index];
            }
            else if (change < 0)
            {
                double delta = neuronWeightUpdates[index] * EtaMinus;
                delta = Math.Max(delta, DeltaMin);
                neuronWeightUpdates[index] = delta;
                neuronPreviousWeightDerivatives[index] = 0;
            }
            else if (change == 0)
            {
                double delta = neuronWeightUpdates[index];
                neuron.Weights[index] -= Sign(neuronWeightDerivatives[index]) * delta;
                neuronPreviousWeightDerivatives[index] = neuronWeightDerivatives[index];
            }
        }

        private static void UpdateThresholdPlus(double[] layerPreviousThresholdDerivatives, double[] layerThresholdDerivatives,
            double[] layerThresholdUpdates, NeuronRProp neuron, int index)
        {
            int change = Sign(layerPreviousThresholdDerivatives[index] * layerThresholdDerivatives[index]);

            if (change > 0)
            {
                layerThresholdUpdates[index] = Math.Min(layerThresholdUpdates[index] * EtaPlus, DeltaMax);
                neuron.Threshold -= Sign(layerThresholdDerivatives[index]) * layerThresholdUpdates[index];
                layerPreviousThresholdDerivatives[index] = layerThresholdDerivatives[index];
            }
            else if (change < 0)
            {
                layerThresholdUpdates[index] = Math.Max(layerThresholdUpdates[index] * EtaMinus, DeltaMin);
                // Forget the previous derivative (as for weights), so the next epoch makes a step
                // in the direction of the new gradient sign:
                layerPreviousThresholdDerivatives[index] = 0;
            }
            else if (change == 0)
            {
                neuron.Threshold -= Sign(layerThresholdDerivatives[index]) * layerThresholdUpdates[index];
                layerPreviousThresholdDerivatives[index] = layerThresholdDerivatives[index];
            }
        }

        protected virtual void CalculateGradient(double[] input)
        {
            // 1. calculate updates for the first layer
            NeuronRProp[] neurons = Layers[0].Neurons;
            double[] weightErrors = _neuronErrors[0];
            double[][] layerWeightsDerivatives = WeightsDerivatives[0];
            double[] layerThresholdDerivatives = ThresholdsDerivatives[0];

            // So, for each neuron of the first layer:
            for (int i = 0; i < neurons.Length; i++)
            {
                var neuron = neurons[i];
                double[] neuronWeightDerivatives = layerWeightsDerivatives[i];

                // for each weight of the neuron:
                for (int j = 0; j < neuron.InputsCount; j++)
                {
                    neuronWeightDerivatives[j] += weightErrors[i] * input[j];
                }
                layerThresholdDerivatives[i] += weightErrors[i];
            }

            // 2. for all other layers
            for (int k = 1; k < Layers.Length; k++)
            {
                neurons = Layers[k].Neurons;
                weightErrors = _neuronErrors[k];
                layerWeightsDerivatives = WeightsDerivatives[k];
                layerThresholdDerivatives = ThresholdsDerivatives[k];

                NeuronRProp[] prevNeurons = Layers[k - 1].Neurons;

                // for each neuron of the layer
                for (int i = 0; i < neurons.Length; i++)
                {
                    double[] neuronWeightDerivatives = layerWeightsDerivatives[i];

                    // for each weight of the neuron
                    for (int j = 0; j < prevNeurons.Length; j++)
                    {
                        neuronWeightDerivatives[j] += weightErrors[i] * prevNeurons[j].Output;
                    }
                    layerThresholdDerivatives[i] += weightErrors[i];
                }
            }
        }

        /// <summary>
        /// Saving the memory file. The file is written atomically by one writer: an exception in the middle leaves
        /// the previous file whole, and the previous version is kept as "{path}.bak" (see FileManager.WriteMemoryFile).
        /// All algorithms save the memory by NetworkParameters.Save
        /// </summary>
        /// <param name="path"></param>
        /// <param name="networkStructure">Structure of the network; null - not checked. The metadata are written from the network itself</param>
        /// <exception cref="ArgumentException">The structure differs from the network (before, its metadata were written
        /// with the neurons of the network, and the file did not match itself); the file is not changed</exception>
        public void SaveMemory(string path, NetworkStructure networkStructure)
        {
            NetworkParameters parameters = ExportParameters();

            if (networkStructure != null)
            {
                parameters.CheckMatches(networkStructure);
            }

            parameters.Save(path);
        }

        private static int Sign(double v)
        {
            if (Math.Abs(v) < 0.00000000000000001) return 0;
            if (v > 0) return 1;
            return -1;
        }
    }
}
