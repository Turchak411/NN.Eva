using NN.Eva.Services;
using System;
using System.Collections.Generic;
using NN.Eva.Core.Database;
using NN.Eva.Models;

namespace NN.Eva.Core
{
    public class Layer
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        private Neuron[] _neuronList;

        private Layer() { }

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

                _neuronList[i] = new Neuron(neuronMemory.Weights, neuronMemory.OffsetValue, neuronMemory.OffsetWeight, activationFunction, alpha);
            }
        }

        #region Handling

        public double[] Handle(double[] data)
        {
            double[] layerResultVector = new double[_neuronList.Length];

            int foreachIndex = 0;

            foreach (double layerResult in layerResultVector)
            {
                layerResultVector[foreachIndex] = _neuronList[foreachIndex].Handle(data);
                foreachIndex++;
            }

            return layerResultVector;
        }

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
