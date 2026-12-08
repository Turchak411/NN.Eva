using System;
using System.Collections.Generic;
using NN.Eva.Core.Database;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    public class NeuralNetwork
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        protected Layer[] _layerList;

        protected NeuralNetwork() { }

        /// <summary>
        /// Network from the clear memory
        /// </summary>
        public NeuralNetwork(int[] neuronsNumberByLayers, double alpha)
            : this(FileManager.ReadClearMemory(), neuronsNumberByLayers, alpha) { }

        /// <summary>
        /// Network from the memory file in the memory folder
        /// (the file is created from the clear memory if it does not exist yet)
        /// </summary>
        public NeuralNetwork(int[] neuronsNumberByLayers, string memoryPath, double alpha)
            : this(FileManager.ReadNetworkMemory(memoryPath), neuronsNumberByLayers, alpha) { }

        /// <summary>
        /// Network from already loaded memory: the memory file is read once,
        /// not once per neuron as before
        /// </summary>
        internal NeuralNetwork(NetworkMemory memory, int[] neuronsNumberByLayers, double alpha)
            : this(memory, neuronsNumberByLayers, alpha, ActivationFunction.Sigmoid) { }

        /// <summary>
        /// Network from already loaded memory with the layers, Alpha and the activation function of the structure
        /// </summary>
        internal NeuralNetwork(NetworkMemory memory, NetworkStructure networkStructure)
            : this(memory, networkStructure.NeuronsByLayers, networkStructure.Alpha, networkStructure.ActivationFunction) { }

        private NeuralNetwork(NetworkMemory memory, int[] neuronsNumberByLayers, double alpha, ActivationFunction activationFunction)
        {
            _layerList = new Layer[neuronsNumberByLayers.Length];

            for (int i = 0; i < neuronsNumberByLayers.Length; i++)
            {
                _layerList[i] = new Layer(memory, neuronsNumberByLayers[i], i, alpha, activationFunction);
            }
        }

        #region Handling

        /// <summary>
        /// Handling data
        /// </summary>
        /// <param name="data"></param>
        /// <param name="errorText"></param>
        /// <returns></returns>
        public double[] Handle(double[] data, ref string errorText)
        {
            // Check for non equaling of input length of data and network's receptors:
            if (data.Length != _layerList[0].GetWeights()[0].Length)
            {
                errorText = String.Format("Expected by network input-vector length: {0}\nInputed data-vector length: {1}", _layerList[0].GetWeights()[0].Length, data.Length);
                return null;
            }

            double[] tempData = data;

            foreach(Layer layer in _layerList)
            {
                tempData = layer.Handle(tempData);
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

            foreach (Layer layer in _layerList)
            {
                tempData = layer.Handle(tempData);
            }

            // There is one double value at the last handle
            return tempData;
        }

        #endregion

        #region Teaching

        public void CalculateErrors(double[] rightAnswersSet)
        {
            _layerList[_layerList.Length - 1].CalcErrorAsOut(rightAnswersSet);

            for (int i = _layerList.Length - 2; i >= 0; i--)
            {
                double[][] nextLayerWeights = _layerList[i + 1].GetWeights();
                double[] nextLayerErrors = _layerList[i + 1].GetNeuronErrors();

                _layerList[i].CalcErrorAsHidden(nextLayerWeights, nextLayerErrors);
            }
        }

        public void TeachBProp(double[] data, double[] rightAnswersSet, double learnSpeed)
        {
            // Подсчет ошибки (внутреннее изменение):
            CalculateErrors(rightAnswersSet);

            // Корректировка весов нейронов:
            double[] answersFromPrevLayer = data;

            foreach (Layer layer in _layerList)
            {
                layer.ChangeWeightsBProp(learnSpeed, answersFromPrevLayer);
                answersFromPrevLayer = layer.GetLastAnswers();
            }
        }

        #endregion

        #region Memory saving/loading

        public void SaveMemory(string path, NetworkStructure networkStructure)
        {
            // Deleting old memory file:
            FileManager.PrepareToSaveMemory(path, networkStructure);

            // Saving
            int foreachIndex = 0;

            foreach (Layer layer in _layerList)
            {
                layer.SaveMemory(foreachIndex, path);
                foreachIndex++;
            }
        }

        #region Database operations

        public void SaveMemoryToDB(int iterations, string networkStructure, Guid userId, DBInserter dbInserter)
        {
            // Saving network info:
            dbInserter.InsertNetwork(Id, userId, iterations, networkStructure);

            // Saving layers info:
            int foreachIndex = 0;

            foreach (Layer layer in _layerList)
            {
                layer.SaveMemoryToDB(Id, userId, foreachIndex, dbInserter);
                foreachIndex++;
            }
        }

        public void DBMemoryAbort(DBDeleter dbDeleter)
        {
            // Deleting weights, neurons, layers and the network row in one transaction:
            dbDeleter.DeleteNetwork(Id);
        }

        #endregion

        #endregion
    }
}
