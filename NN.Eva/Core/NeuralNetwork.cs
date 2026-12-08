using System;
using System.Collections.Generic;
using NN.Eva.Core.Database;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    /// <summary>
    /// Feed-forward network trained by BProp.
    /// Thread safety: Handle and HandleUnsafe do not change the network and can be called from several threads at once.
    /// TeachBProp, SaveMemory and other changing methods are not thread-safe: do not call them concurrently
    /// with each other or with Handle (Handle would see partially changed weights)
    /// </summary>
    public class NeuralNetwork
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        protected Layer[] _layerList;

        protected NeuralNetwork() { }

        /// <summary>
        /// Copy with its own weights: training the copy does not change this network
        /// </summary>
        internal NeuralNetwork Clone()
        {
            var copy = new NeuralNetwork { _layerList = new Layer[_layerList.Length] };

            for (int i = 0; i < _layerList.Length; i++)
            {
                copy._layerList[i] = _layerList[i].Clone();
            }

            return copy;
        }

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
            : this(memory, memory.Metadata.InputVectorLength, neuronsNumberByLayers, alpha, ActivationFunction.Sigmoid) { }

        /// <summary>
        /// Network from already loaded memory with the layers, Alpha and the activation function of the structure
        /// </summary>
        internal NeuralNetwork(NetworkMemory memory, NetworkStructure networkStructure)
            : this(memory, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers, networkStructure.Alpha, networkStructure.ActivationFunction) { }

        /// <exception cref="System.IO.InvalidDataException">The memory does not match the structure: another metadata,
        /// a missing or duplicated neuron, a wrong count of weights. Before, a missing neuron was found only by its index,
        /// and a wrong count of weights failed later (or, if there were fewer weights, inputs were ignored silently)</exception>
        private NeuralNetwork(NetworkMemory memory, int inputVectorLength, int[] neuronsNumberByLayers, double alpha, ActivationFunction activationFunction)
        {
            MemoryChecker.CheckMatches(memory, new NetworkStructure { InputVectorLength = inputVectorLength, NeuronsByLayers = neuronsNumberByLayers });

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
            // Check for non equaling of input length of data and network's receptors
            // (before, an array of all the weights of the first layer was created for this check on every call):
            if (data.Length != InputVectorLength)
            {
                errorText = String.Format("Expected by network input-vector length: {0}\nInputed data-vector length: {1}", InputVectorLength, data.Length);
                return null;
            }

            return Compute(data);
        }

        /// <summary>
        /// Length of the input vector of the network
        /// </summary>
        internal int InputVectorLength => _layerList[0].InputsCount;

        /// <summary>
        /// Forward pass that does not change the network (before, every neuron stored its answer,
        /// so Handle from another thread during training changed the answers TeachBProp used)
        /// </summary>
        private double[] Compute(double[] data)
        {
            double[] tempData = data;

            foreach (Layer layer in _layerList)
            {
                tempData = layer.Compute(tempData);
            }

            return tempData;
        }

        /// <summary>
        /// Handling data without vector's length check
        /// </summary>
        /// <param name="data"></param>
        /// <returns></returns>
        public double[] HandleUnsafe(double[] data)
        {
            return Compute(data);
        }

        #endregion

        #region Teaching

        public void CalculateErrors(double[] rightAnswersSet)
        {
            _layerList[_layerList.Length - 1].CalcErrorAsOut(rightAnswersSet);

            // The neurons of the next layer are read directly (before, arrays of their weights and errors
            // were created for every layer on every example):
            for (int i = _layerList.Length - 2; i >= 0; i--)
            {
                _layerList[i].CalcErrorAsHidden(_layerList[i + 1]);
            }
        }

        /// <summary>
        /// One BProp step on one example. The forward pass is made here (before, the answers stored
        /// by the preceding Handle were used; Handle no longer stores them)
        /// </summary>
        public void TeachBProp(double[] data, double[] rightAnswersSet, double learnSpeed)
        {
            Teach(data, rightAnswersSet, learnSpeed);
        }

        /// <summary>
        /// One BProp step on one example without allocations: the answers of the layers are kept in their buffers.
        /// Returns the error of the example before the step: half of the sum of squared errors of the outputs
        /// </summary>
        internal double Teach(double[] data, double[] rightAnswersSet, double learnSpeed)
        {
            // Forward pass with storing the answers of the neurons:
            double[] tempData = data;

            foreach (Layer layer in _layerList)
            {
                tempData = layer.Forward(tempData);
            }

            double error = _layerList[_layerList.Length - 1].GetHalfSquaredError(rightAnswersSet);

            // Подсчет ошибки (внутреннее изменение):
            CalculateErrors(rightAnswersSet);

            // Корректировка весов нейронов:
            double[] answersFromPrevLayer = data;

            foreach (Layer layer in _layerList)
            {
                layer.ChangeWeightsBProp(learnSpeed, answersFromPrevLayer);
                answersFromPrevLayer = layer.LastForwardAnswers;
            }

            return error;
        }

        #endregion

        #region Memory saving/loading

        /// <summary>
        /// Saving the memory file. The file is written atomically by one writer: an exception in the middle leaves
        /// the previous file whole, and the previous version is kept as "{path}.bak" (see FileManager.WriteMemoryFile)
        /// </summary>
        public void SaveMemory(string path, NetworkStructure networkStructure)
        {
            FileManager.WriteMemoryFile(path, fileWriter =>
            {
                FileManager.WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

                for (int i = 0; i < _layerList.Length; i++)
                {
                    _layerList[i].WriteMemory(fileWriter, i);
                }
            });
        }

        #region Database operations

        /// <summary>
        /// Saving the network to the database in one transaction: all rows are saved, or nothing
        /// (before, every row was a separate query with its own connection, and a failure left a part of the network)
        /// </summary>
        /// <exception cref="MySql.Data.MySqlClient.MySqlException">The database is not available or an insert failed: nothing is saved
        /// (before, the errors were only logged, row by row)</exception>
        public void SaveMemoryToDB(int iterations, string networkStructure, Guid userId, DBInserter dbInserter)
        {
            dbInserter.InsertNetworkMemory(ToDBRecord(iterations, networkStructure, userId));
        }

        /// <summary>
        /// Network's rows for the database
        /// </summary>
        internal NetworkDBRecord ToDBRecord(int iterations, string networkStructure, Guid userId)
        {
            var record = new NetworkDBRecord
            {
                Id = Id,
                UserId = userId,
                SavingDate = DBInserter.GetSavingDate(),
                NetworkStructure = networkStructure,
                Iterations = iterations
            };

            for (int i = 0; i < _layerList.Length; i++)
            {
                record.Layers.Add(_layerList[i].ToDBRecord());
            }

            return record;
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
