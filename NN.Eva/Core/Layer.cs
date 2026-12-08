using NN.Eva.Services;
using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Core.Database;
using NN.Eva.Models;

namespace NN.Eva.Core
{
    public class Layer
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        private Neuron[] _neuronList;

        /// <summary>
        /// Answers of the neurons in the training forward pass (Forward): the buffer is allocated once,
        /// not on every example (6.4)
        /// </summary>
        private double[] _answers;

        private Layer(Neuron[] neurons)
        {
            _neuronList = neurons;
            _answers = new double[neurons.Length];
        }

        /// <summary>
        /// Copy with its own weights
        /// </summary>
        internal Layer Clone()
        {
            return new Layer(_neuronList.Select(neuron => neuron.Clone()).ToArray());
        }

        /// <summary>
        /// Layer from the clear memory
        /// </summary>
        public Layer(int neuronCount, int layerNumber, double alpha)
            : this(FileManager.ReadClearMemory(), neuronCount, layerNumber, alpha) { }

        /// <summary>
        /// Layer from the memory file in the memory folder
        /// </summary>
        public Layer(int neuronCount, int layerNumber, string memoryPath, double alpha)
            : this(FileManager.ReadNetworkMemory(memoryPath), neuronCount, layerNumber, alpha) { }

        /// <summary>
        /// Layer from already loaded memory (the memory file is read once for the whole network)
        /// </summary>
        internal Layer(NetworkMemory memory, int neuronCount, int layerNumber, double alpha)
            : this(memory, neuronCount, layerNumber, alpha, ActivationFunction.Sigmoid) { }

        /// <summary>
        /// Layer from already loaded memory with the activation function of the network
        /// (before, it was always the sigmoid)
        /// </summary>
        internal Layer(NetworkMemory memory, int neuronCount, int layerNumber, double alpha, ActivationFunction activationFunction)
        {
            _neuronList = new Neuron[neuronCount];

            for (int i = 0; i < neuronCount; i++)
            {
                NeuronMemory neuronMemory = memory.GetNeuron(layerNumber, i);

                // The network gets its own copy of the weights: networks loaded from one memory object are independent
                _neuronList[i] = new Neuron((double[])neuronMemory.Weights.Clone(), neuronMemory.OffsetValue, neuronMemory.OffsetWeight, activationFunction, alpha);
            }

            _answers = new double[neuronCount];
        }

        #region Handling

        /// <summary>
        /// Forward pass of training: the answers of the neurons are stored for TeachBProp. Not thread-safe
        /// </summary>
        public double[] Handle(double[] data)
        {
            double[] layerResultVector = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                layerResultVector[i] = _neuronList[i].Handle(data);
            }

            return layerResultVector;
        }

        /// <summary>
        /// Forward pass without changing the layer (inference): can be called from several threads at once
        /// </summary>
        internal double[] Compute(double[] data)
        {
            double[] layerResultVector = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                layerResultVector[i] = _neuronList[i].Compute(data);
            }

            return layerResultVector;
        }

        /// <summary>
        /// Forward pass of training (TeachBProp): the answers are stored in the neurons and in the buffer of the layer,
        /// which is returned. The buffer is overwritten by the next call. Not thread-safe
        /// </summary>
        internal double[] Forward(double[] data)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _answers[i] = _neuronList[i].Handle(data);
            }

            return _answers;
        }

        /// <summary>
        /// Answers of the last Forward call (the buffer itself, without copying)
        /// </summary>
        internal double[] LastForwardAnswers => _answers;

        /// <summary>
        /// Length of the input vector of the layer
        /// </summary>
        internal int InputsCount => _neuronList[0].Weights.Length;

        #endregion

        #region Teaching

        #region Error calculating

        public void CalcErrorAsOut(double[] rightAnswersSet)
        {
            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                neuron.CalcErrorForOutNeuron(rightAnswersSet[foreachIndex]);
                foreachIndex++;
            }
        }

        public void CalcErrorAsHidden(double[][] nextLayerWeights, double[] nextLayerErrors)
        {
            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                neuron.CalcErrorForHiddenNeuron(foreachIndex, nextLayerWeights, nextLayerErrors);
                foreachIndex++;
            }
        }

        /// <summary>
        /// Errors of a hidden layer from the neurons of the next layer, without arrays of their weights and errors
        /// </summary>
        internal void CalcErrorAsHidden(Layer nextLayer)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].CalcErrorForHiddenNeuron(i, nextLayer._neuronList);
            }
        }

        /// <summary>
        /// Half of the sum of squared errors of the answers of the last Forward call (the layer is the output one)
        /// </summary>
        internal double GetHalfSquaredError(double[] rightAnswersSet)
        {
            double sum = 0;

            for (int i = 0; i < _answers.Length; i++)
            {
                double delta = rightAnswersSet[i] - _answers[i];
                sum += delta * delta;
            }

            return sum / 2;
        }

        #endregion

        #region Weights changing

        public void ChangeWeightsBProp(double learnSpeed, double[] answersFromPrevLayer)
        {
            foreach (Neuron neuron in _neuronList)
            {
                neuron.ChangeWeightsBProp(learnSpeed, answersFromPrevLayer);
            }
        }

        #endregion

        public double[] GetLastAnswers()
        {
            double[] lastAnswers = new double[_neuronList.Length];

            int foreachIndex = 0;

            foreach (double lastAnswer in lastAnswers)
            {
                lastAnswers[foreachIndex] = _neuronList[foreachIndex].LastAnswer;
                foreachIndex++;
            }

            return lastAnswers;
        }

        public double[][] GetWeights()
        {
            double[][] weights = new double[_neuronList.Length][];

            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                weights[foreachIndex] = neuron.Weights;
                foreachIndex++;
            }

            return weights;
        }

        public double[] GetNeuronErrors()
        {
            double[] errors = new double[_neuronList.Length];

            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                errors[foreachIndex] = neuron.Error;
                foreachIndex++;
            }

            return errors;
        }

        #endregion

        #region Memory operations

        public void SaveMemory(int layerNumber, string path)
        {
            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                neuron.SaveMemory(layerNumber, foreachIndex, path);
                foreachIndex++;
            }
        }

        #region Database operations

        public void SaveMemoryToDB(Guid networkId, Guid userId, int number, DBInserter dbInserter)
        {
            // Saving layer info:
            dbInserter.InsertLayer(Id, userId, networkId, number);

            // Saving neurons info:
            int foreachIndex = 0;

            foreach (Neuron neuron in _neuronList)
            {
                neuron.SaveMemoryToDB(Id, userId, foreachIndex, dbInserter);
                foreachIndex++;
            }
        }

        /// <summary>
        /// Deleting weights and neurons of this layer from database.
        /// The layer row itself is deleted together with the network (see DBDeleter.DeleteNetwork).
        /// </summary>
        /// <param name="networkId">Not used, kept for compatibility</param>
        /// <param name="dbDeleter"></param>
        public void DBMemoryAbort(Guid networkId, DBDeleter dbDeleter)
        {
            // Deleting weights of each neuron:
            foreach (Neuron neuron in _neuronList)
            {
                neuron.DBMemoryAbort(Id, dbDeleter);
            }

            // Deleting all neurons of the layer with one query:
            dbDeleter.DeleteFromTableNeurons(Id);
        }

        #endregion

        #endregion
    }
}
