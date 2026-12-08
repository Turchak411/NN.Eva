using System;
using System.IO;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// LastTrainingSuccess is the result of the last Train() call only
    /// </summary>
    public class UnitTestSingleNetworkTeacher
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private static readonly DateTime OldWriteTime = new DateTime(2000, 1, 1, 0, 0, 0, DateTimeKind.Utc);

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "SingleNetworkTeacherTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        private SingleNetworkTeacher CreateTeacher()
        {
            return new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(FileManager.ReadClearMemory(_memoryLocation), Structure.NeuronsByLayers, Structure.Alpha),
                NetworkStructure = Structure,
                TrainingConfiguration = CreateConfiguration(0, 2),
                InputDatasets = new[] { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } },
                OutputDatasets = new[] { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } },
                MemoryLocation = _memoryLocation
            };
        }

        private static TrainingConfiguration CreateConfiguration(int startIteration, int endIteration)
        {
            return new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = startIteration,
                EndIteration = endIteration
            };
        }

        [Test]
        public void Train_FailedAfterSuccessful_ReportsFailure()
        {
            SingleNetworkTeacher teacher = CreateTeacher();

            teacher.Train();
            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);

            // The next part fails: the input vectors are longer than the network's input
            File.SetLastWriteTimeUtc(_memoryLocation.NetworkMemoryFilePath, OldWriteTime);
            teacher.TrainingConfiguration = CreateConfiguration(2, 4);
            teacher.InputDatasets = new[] { new double[] { 0, 0, 0 } };
            teacher.OutputDatasets = new[] { new double[] { 0 } };

            teacher.Train();

            ClassicAssert.IsFalse(teacher.LastTrainingSuccess, "Before, the flag stayed true after the first successful part");
            ClassicAssert.AreEqual(OldWriteTime, File.GetLastWriteTimeUtc(_memoryLocation.NetworkMemoryFilePath),
                            "The memory is not overwritten by a network whose training was broken off");
        }

        [Test]
        public void Train_NothingToTrainAfterSuccessful_ReportsFailure()
        {
            SingleNetworkTeacher teacher = CreateTeacher();

            teacher.Train();
            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);

            teacher.TrainingConfiguration = CreateConfiguration(4, 4);
            teacher.Train();
            ClassicAssert.IsFalse(teacher.LastTrainingSuccess, "No iterations");

            teacher.TrainingConfiguration = CreateConfiguration(0, 2);
            teacher.Train();
            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);

            teacher.InputDatasets = null;
            teacher.Train();
            ClassicAssert.IsFalse(teacher.LastTrainingSuccess, "No datasets");

            teacher.Network = null;
            teacher.Train();
            ClassicAssert.IsFalse(teacher.LastTrainingSuccess, "No network");
        }

        [Test]
        public void Train_Successful_MemorySaved()
        {
            SingleNetworkTeacher teacher = CreateTeacher();

            teacher.Train();

            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            ClassicAssert.IsTrue(File.Exists(_memoryLocation.NetworkMemoryFilePath));
            ClassicAssert.IsTrue(new MemoryChecker().IsValid(_memoryLocation.NetworkMemoryFilePath, Structure));
        }
    }
}
