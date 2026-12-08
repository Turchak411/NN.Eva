using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Training split into parts by iterationsToPause: the parameters are checked (3.5)
    /// and the parts do not change the result of training (3.6)
    /// </summary>
    public class UnitTestTrainingParts
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private static readonly double[][] InputSets = { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } };

        private static readonly double[][] OutputSets = { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } };

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "TrainingPartsTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        #region 3.5: parameters

        [TestCase(0, 10, 5, ExpectedResult = "0-5 5-10")]
        [TestCase(0, 11, 5, ExpectedResult = "0-5 5-10 10-11")]
        [TestCase(3, 10, 5, ExpectedResult = "3-8 8-10")]
        [TestCase(0, 10, 10, ExpectedResult = "0-10")]
        [TestCase(0, 10, 100, ExpectedResult = "0-10")]
        [TestCase(0, 10, -1, ExpectedResult = "0-10")]
        [TestCase(0, 3, 1, ExpectedResult = "0-1 1-2 2-3")]
        [TestCase(int.MaxValue - 3, int.MaxValue, 2, ExpectedResult = "2147483644-2147483646 2147483646-2147483647")]
        public string Split_Parts(int start, int end, int iterationsToPause)
        {
            return string.Join(" ", TrainingSchedule.Split(start, end, iterationsToPause).Select(p => p.Start + "-" + p.End));
        }

        [TestCase(0, 10, 0)]
        [TestCase(0, 10, -2)]
        [TestCase(0, 0, -1)]
        [TestCase(5, 5, 1)]
        [TestCase(10, 5, -1)]
        [TestCase(-1, 5, -1)]
        public void Validate_WrongIterations_Throws(int start, int end, int iterationsToPause)
        {
            var configuration = new TrainingConfiguration { StartIteration = start, EndIteration = end };

            // Before, the list of parts grew until OutOfMemoryException (or the training failed without a reason):
            Assert.Throws<ArgumentOutOfRangeException>(() => TrainingSchedule.Validate(configuration, iterationsToPause));
            Assert.Throws<ArgumentOutOfRangeException>(() => TrainingSchedule.Split(start, end, iterationsToPause));
        }

        [Test]
        public void Validate_NullConfiguration_Throws()
        {
            Assert.Throws<ArgumentNullException>(() => TrainingSchedule.Validate(null, -1));
        }

        [Test]
        public void ServiceTrain_ZeroIterationsToPause_Throws()
        {
            var configuration = new TrainingConfiguration { StartIteration = 0, EndIteration = 10 };

            // The arguments are checked before anything else, also when there is no network:
            Assert.Throws<ArgumentOutOfRangeException>(() => new ServiceEvaNN().Train(configuration, iterationsToPause: 0));
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                new ServiceEvaNN().Train(new TrainingConfiguration { StartIteration = 10, EndIteration = 10 }));
            Assert.Throws<ArgumentNullException>(() => new ServiceEvaNN().Train(null));
        }

        #endregion

        #region 3.6: the parts do not change the result

        /// <summary>
        /// Teacher of the network in memory.txt (the clear memory if there is no file), as NetworksTeacher loads it
        /// </summary>
        private SingleNetworkTeacher CreateTeacher(TrainingAlgorithmType algorithm)
        {
            return new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(FileManager.ReadNetworkMemory(_memoryLocation, MemoryLocation.NetworkMemoryFileName), Structure),
                NetworkStructure = Structure,
                TrainingConfiguration = CreateConfiguration(algorithm, 0, 1),
                InputDatasets = InputSets,
                OutputDatasets = OutputSets,
                MemoryLocation = _memoryLocation
            };
        }

        private static TrainingConfiguration CreateConfiguration(TrainingAlgorithmType algorithm, int startIteration, int endIteration)
        {
            return new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = startIteration,
                EndIteration = endIteration
            };
        }

        /// <summary>
        /// Training from the clear memory by parts; one teacher for all parts (as NetworksTeacher.TrainNet does)
        /// or a new teacher for every part (as every part was trained before). Returns the trained memory file
        /// </summary>
        private string TrainFromClearMemory(TrainingAlgorithmType algorithm, int iterations, int iterationsToPause, bool newTeacherForEveryPart = false)
        {
            // memory.txt is created again from the clear memory:
            File.Delete(_memoryLocation.NetworkMemoryFilePath);

            SingleNetworkTeacher teacher = CreateTeacher(algorithm);

            foreach (var part in TrainingSchedule.Split(0, iterations, iterationsToPause))
            {
                if (newTeacherForEveryPart)
                {
                    teacher = CreateTeacher(algorithm);
                }

                teacher.TrainingConfiguration = CreateConfiguration(algorithm, part.Start, part.End);
                teacher.Train();

                ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            }

            return File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);
        }

        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        public void RProp_TrainingByParts_SameAsWhole(TrainingAlgorithmType algorithm)
        {
            string wholeTraining = TrainFromClearMemory(algorithm, 30, -1);
            string trainingByParts = TrainFromClearMemory(algorithm, 30, 7);

            ClassicAssert.AreEqual(wholeTraining, trainingByParts, "RProp keeps its step sizes and gradients between the parts");

            // Before, every part started with the initial step sizes, so the result depended on iterationsToPause:
            string trainingByResetParts = TrainFromClearMemory(algorithm, 30, 7, newTeacherForEveryPart: true);
            ClassicAssert.AreNotEqual(wholeTraining, trainingByResetParts, "Control: resetting RProp between the parts changes the result");
        }

        [Test]
        public void RProp_NotContinuingPart_StartsFromNetworkWithNewTrainer()
        {
            string memoryPath = _memoryLocation.NetworkMemoryFilePath;

            SingleNetworkTeacher teacher = CreateTeacher(TrainingAlgorithmType.RProp);
            teacher.TrainingConfiguration = CreateConfiguration(TrainingAlgorithmType.RProp, 0, 10);
            teacher.Train();
            string afterFirstTraining = File.ReadAllText(memoryPath);

            // A new training from the beginning (StartIteration is not the previous EndIteration) does not continue
            // the trainer of the previous training: it starts from Network (the network trained by the first one, in memory)
            // with the initial step sizes, as a new teacher of the saved network does
            teacher.Train();
            string afterSecondTraining = File.ReadAllText(memoryPath);

            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            ClassicAssert.AreNotEqual(afterFirstTraining, afterSecondTraining, "The second training goes on from the trained network");

            File.WriteAllText(memoryPath, afterFirstTraining);
            SingleNetworkTeacher newTeacher = CreateTeacher(TrainingAlgorithmType.RProp);
            newTeacher.TrainingConfiguration = CreateConfiguration(TrainingAlgorithmType.RProp, 0, 10);
            newTeacher.Train();

            ClassicAssert.AreEqual(File.ReadAllText(memoryPath), afterSecondTraining);
        }

        [Test]
        public void GeneticAlg_NextPart_ContinuesWithPopulation()
        {
            SingleNetworkTeacher teacher = CreateTeacher(TrainingAlgorithmType.GeneticAlg);

            teacher.TrainingConfiguration = CreateConfiguration(TrainingAlgorithmType.GeneticAlg, 0, 2);
            teacher.Train();
            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);

            // The next part continues with the population, it does not create a new one from the memory file
            // (before, the corrupted file would be read here):
            File.WriteAllText(_memoryLocation.NetworkMemoryFilePath, "not a memory file");

            teacher.TrainingConfiguration = CreateConfiguration(TrainingAlgorithmType.GeneticAlg, 2, 4);
            teacher.Train();

            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            ClassicAssert.IsTrue(new MemoryChecker().IsValid(_memoryLocation.NetworkMemoryFilePath, Structure),
                          "The best network of the population is saved");
        }

        #endregion
    }
}
